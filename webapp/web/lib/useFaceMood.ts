"use client";
// /speak (อักษรเป็นเสียง): the optional face reading that colours the voice. It reuses the app's existing pieces unchanged — the shared
// MediaPipe detector (lib/detector.ts) for the 68 face points, the trained face model through sign-api /v1/face (lib/expression.ts), and the
// blendshape rules (EmotionMeter) only while that model is not available. The camera stays small and at a low frame rate (≈ 8 fps):
// the face is a hint for the voice, not the main job of the page. Nothing here is sent anywhere except the face crops to /v1/face.
import { useCallback, useEffect, useRef, useState } from "react";
import { getDetector } from "./detector";
import { mediaErrorMessage } from "./camera";
import { ExpressionModel } from "./expression";
import { EmotionMeter } from "./holistic";

export type FaceStatus = "off" | "starting" | "on" | "denied" | "error";
export type Reading = { t: number; emotion: string; conf: number };
/** What the voice will use: one of the 7 FER classes the TTS knows, and how strongly (the server limits it again). */
export type VoiceMood = { emotion: string; intensity: number; score: number };

const WINDOW_MS = 3000;            // the last 3 s of the face decide the mood of the next sentence
const MIN_SCORE = 0.5;             // same bar as modules/face_fer.speech_affect (min_conf 0.5): a weak reading stays neutral
export const NEUTRAL: VoiceMood = { emotion: "neutral", intensity: 0, score: 0 };

/** The mood of the last few seconds: confidence-weighted share of each class; neutral unless one emotion clearly leads. */
export function moodOf(rs: Reading[], now: number): VoiceMood {
  const win = rs.filter((r) => now - r.t <= WINDOW_MS);
  if (win.length < 3) return NEUTRAL;
  const sc: Record<string, number> = {};
  for (const r of win) sc[r.emotion] = (sc[r.emotion] ?? 0) + (r.emotion === "neutral" ? Math.max(r.conf, 0.5) : r.conf);
  for (const k of Object.keys(sc)) sc[k] /= win.length;
  const top = Object.entries(sc).filter(([k]) => k !== "neutral" && k !== "unknown").sort((a, b) => b[1] - a[1])[0];
  if (!top || top[1] < MIN_SCORE || top[1] <= (sc.neutral ?? 0)) return NEUTRAL;
  const lead = Math.min(1, Math.max(0, (top[1] - (sc.neutral ?? 0)) * 1.5));
  return { emotion: top[0], intensity: Math.round((0.25 + 0.5 * lead) * 100) / 100, score: top[1] };   // the face model's scale (0.25–0.75)
}

export function useFaceMood(enabled: boolean) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [status, setStatus] = useState<FaceStatus>("off");
  const [errorText, setErrorText] = useState("");          // Thai explanation of a camera failure (permission, no camera, http, …)
  const [mood, setMood] = useState<VoiceMood>(NEUTRAL);
  const [seen, setSeen] = useState(false);                     // a face is in view right now
  const readings = useRef<Reading[]>([]);

  useEffect(() => {
    if (!enabled) { setStatus("off"); setMood(NEUTRAL); setSeen(false); readings.current = []; return; }
    let stop = false, timer = 0, stream: MediaStream | null = null;
    const expr = new ExpressionModel(), meter = new EmotionMeter();
    setStatus("starting");
    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      } catch (e) {
        if (!stop) { setErrorText(mediaErrorMessage(e, "camera")); setStatus((e as DOMException)?.name === "NotAllowedError" ? "denied" : "error"); }
        return;
      }
      if (stop) { stream.getTracks().forEach((t) => t.stop()); return; }
      const v = videoRef.current;
      if (!v) { stream.getTracks().forEach((t) => t.stop()); return; }
      v.srcObject = stream;
      try { await v.play(); } catch { /* autoplay of a muted inline video is allowed; play() can still reject on an aborted load */ }
      void expr.load();
      let det;
      try { det = await getDetector(); } catch { if (!stop) setStatus("error"); return; }
      if (stop) return;
      setStatus("on");
      let lastFace = 0, lastUi = 0, n = 0;
      const tick = async () => {
        if (stop) return;
        const t0 = performance.now();
        if (!document.hidden && v.readyState >= 2 && v.videoWidth) {
          try {
            const f = await det.detect(v, t0, true);
            if (stop) return;
            const t = performance.now();
            if (f && f.face.length === 68) {
              lastFace = t;
              const m = expr.failed ? null : expr.update(v, v.videoWidth, v.videoHeight, f.face, t0, [f.lh, f.rh]);
              const b = f.bs?.length ? meter.update(f.bs) : null;
              const r = m ?? (expr.failed ? b : null);
              if (r) { readings.current.push({ t, emotion: r.emotion, conf: r.level }); }
            }
            const rs = readings.current;
            while (rs.length && t - rs[0].t > WINDOW_MS + 500) rs.shift();
            if (t - lastUi > 350 || n++ < 2) {                // the screen follows ~3 times a second (no re-render per frame)
              lastUi = t;
              setSeen(t - lastFace < 1200);
              setMood((old) => { const m = moodOf(rs, t); return m.emotion === old.emotion && Math.abs(m.intensity - old.intensity) < 0.05 ? old : m; });
            }
          } catch { /* one bad frame: keep going */ }
        }
        timer = window.setTimeout(tick, Math.max(20, 120 - (performance.now() - t0)));
      };
      void tick();
    })();
    return () => {
      stop = true;
      window.clearTimeout(timer);
      stream?.getTracks().forEach((t) => t.stop());
      if (videoRef.current) videoRef.current.srcObject = null;
      expr.reset();
    };
  }, [enabled]);

  /** The mood to send with the sentence being spoken now (computed fresh, not the last rendered value). */
  const snapshot = useCallback((): VoiceMood => (enabled && status === "on" ? moodOf(readings.current, performance.now()) : NEUTRAL), [enabled, status]);

  return { videoRef, status, mood, seen, snapshot, errorText };
}
