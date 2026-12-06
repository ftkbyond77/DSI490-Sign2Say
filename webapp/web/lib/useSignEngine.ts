"use client";
// The sign → text engine shared by every screen that has a camera (/sign, /sign/live, /chat): webcam + MediaPipe Holistic in the
// browser, manual recording or live mode (hands up = an utterance starts, hands down = it ends) (video files: lib/useVideoEngine.ts), the server request
// with streamed progress, and speech. The logic is the one of the original SignStudio (components/SignStudio.tsx, kept at /classic);
// only the UI moved out, so each screen draws it its own way.
import { useCallback, useEffect, useRef, useState } from "react";
import { openWidestCamera } from "@/lib/camera";
import { ExpressionModel, type FaceCrop } from "@/lib/expression";
import { drawV2 as draw, EmotionMeter, FRAMING_P99, handScale, handsRaised, handsUp, handsUpReal, Normalizer, parts, type Delegate, type Emotion, type LmFrame, type Tone } from "@/lib/holistic";
import { createDetector, getDetector, preloadDetector, replaceDetector, type Detector } from "@/lib/detector";   // MediaPipe in a Web Worker (main-thread fallback inside)
import { info, openLive, speak, translateBody, translateFramesStream, warmVoice, vocabList, type LiveSocket, type LiveWords, type Options, type Progress, type TranslateResult } from "@/lib/api";
import { b64ToBytes, playWav, unlockAudio } from "@/lib/audio";
import { sayable } from "@/lib/shown";
import { DEFAULT_PRONOUN, isPronoun, spokenText, type Pronoun, type WordEdit } from "@/lib/sentence";
import { signWords } from "@/lib/mysigns";
import { parseFaceEvery } from "@/lib/faceCadence";
import { frameTap, resultTap } from "@/lib/capture";        // v12 prompted live capture (no-op unless a capture session is open)

type CapturePerf = { mode: "default" | "nofx"; fps?: number; face_every?: number };

export type Status = "idle" | "loading" | "camera" | "recording" | "recorded" | "processing";
export type Mode = "manual" | "live";
export type LiveState = "waiting" | "signing" | "processing";
export type LiveRules = { preroll_ms?: number; tail_ms?: number; wrist_grace_ms?: number; cap_cut?: boolean };
export type ModelInfo = { version?: string; conversation_concepts?: number; concepts_full?: number; llm?: boolean; live?: LiveRules };

const LIVE_PREROLL_MS = 500;   // frames kept from before the hands went up
const LIVE_UP_MS = 250;        // hands up this long → an utterance starts
export const LIVE_END_OPTIONS = [900, 1500, 2500];   // hands down this long → the utterance is complete (word-by-word signers need longer)
const LIVE_MAX_MS = 20000;
const MIN_SIGN_MS = 600;       // the model's shortest sign is 14 frames at 25 fps (0.56 s): shorter input cannot hold a sign
const LIVE_MIN_MS = 1200;      // live mode: a scratch / adjusting the body is shorter than a signed word with its hold
const LIVE_MIN_UP_MS = 600;    // … and the hands must have been up (signing height) this long in total
// Early request (latency only, same answer): the live request is built from the frames up to lastUp + 400 ms — those are known 400 ms after the hands go
// down, long before the end-of-sentence wait (0.9–2.5 s) is over. So the SAME request is sent SPEC_AFTER_MS after the hands go down; at the end it is used if
// nothing changed (hands still down, same resting-face baseline), else dropped and the request is sent as before. The words, statuses and sentence are exactly
// what the old flow would show — nothing is displayed or spoken before the sentence is over. ?spec=0 turns it off.
const SPEC_AFTER_MS = 500;
// latency opt3: the early request leaves at the START of the first camera frame past lastUp + tail (before that frame goes through MediaPipe — its
// landmarks are not part of the request: it only proves that every earlier frame is in), one MediaPipe frame time (~70-140 ms) sooner. If that frame
// turns out to show the hands up, the early request is dropped exactly as before.
// Start–Stop (manual): the recording is complete when ■ is pressed, so the SAME request the "แปลท่าที่บันทึก" button would send leaves as soon as
// the camera loop has passed the last recorded frame (+ the face-crop window, 100 ms); the button uses its answer (and the prefetched voice) only when
// the request it builds now is identical (frames, options, face crops, personal signs; resting-face baseline within the live tolerance) — else it sends
// its own, as before. ?spec=0 turns both off.
const MANUAL_CROP_MS = 100;    // lib/expression.ts takeCrops keeps crops up to the last frame + 100 ms
// v12 live rules (prompt-opt-v12 3E), shipped by the MODEL (config.json "live" via /v1/info), so model-v10 keeps exactly the v10 behaviour:
//   preroll / tail: frames kept before the hands went up / after the last hands-up (v10 500 / 400; v12 1500 / 800 recovers the whole-clip
//   WER on web-rate sentences, scripts/v12_live_rules.py) · wrist_grace_ms: the body-pose wrist keeps an utterance open only this long after
//   the last real 21-point hand (runaway utterances) · cap_cut: at the 20 s cap, cut at the longest hands-down gap of the last 5 s.
const LIVE = { preroll: LIVE_PREROLL_MS, tail: 400, wristGrace: 0, capCut: false };
export function applyLiveRules(r?: LiveRules) {
  LIVE.preroll = r?.preroll_ms ?? LIVE_PREROLL_MS; LIVE.tail = r?.tail_ms ?? 400;
  LIVE.wristGrace = r?.wrist_grace_ms ?? 0; LIVE.capCut = !!r?.cap_cut;
}
const lat = (name: string, t = performance.now()) => { try { console.debug("[lat]", name, Math.round(t)); } catch { /* no console */ } };
// (measured: a resting-face baseline off by up to ±0.10 per blendshape changed no word, status, probability, sentence or emotion in 24 recorded utterances)
const sameBaseline = (a: number[] | null, b: number[] | null) => (!a && !b) || (!!a && !!b && a.length === b.length && a.every((x, i) => Math.abs(x - b[i]) <= 0.1));
const BASELINE_FRAMES = 75;    // resting face (hands down) kept for the experimental question cue

export const STAGE_TH: Record<string, string> = {
  browser: "MediaPipe ในเบราว์เซอร์ (แยกจุด landmark)", upload: "ส่งข้อมูลให้เซิร์ฟเวอร์", received: "เซิร์ฟเวอร์รับข้อมูลแล้ว",
  mediapipe: "เซิร์ฟเวอร์แยกจุด landmark จากวิดีโอ", schema: "จัดรูปท่าทาง", tagger: "หาช่วงที่ทำท่ามือ", spotting: "จำคำภาษามือ",
  face: "อ่านสีหน้า", language: "เรียบเรียงประโยค", tts: "สร้างเสียงพูด", done: "เสร็จ",
};

const durMs = (f: LmFrame[]) => (f.length > 1 ? f[f.length - 1].t - f[0].t : 0);
const median = (rows: number[][]) => rows[0].map((_, j) => { const v = rows.map((r) => r[j]).sort((a, b) => a - b); return v[v.length >> 1]; });
export const load = <T,>(k: string, d: T): T => { try { const v = localStorage.getItem(k); return v ? (JSON.parse(v) as T) : d; } catch { return d; } };
export const save = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };

export const DEFAULT_OPTS: Options = { vocab: "conversation", llm: true, speak: "confident", faceQuestion: false, alphabet: "en", minP: 0.8, voice: "male" };

/** Settings shared by every screen (and remembered in this browser) — the same keys the original studio used. */
export function useSignSettings() {
  const [opts, setOpts] = useState<Options>(DEFAULT_OPTS);
  const [endMs, setEndMs] = useState(1500);
  const [autoLight, setAutoLight] = useState(false);
  // the user's word for “I” — kept apart from opts: it never goes into the translate request (the request, and its early copy, stay identical)
  const [pronoun, setPronounState] = useState<Pronoun>(DEFAULT_PRONOUN);
  const setPronoun = useCallback((p: Pronoun) => { setPronounState(p); save("thaislm.pronoun", p); }, []);   // saved on the user's choice only (a mount never overwrites it)   // pitty: off by default — whole-frame correction washed out skin, hands missed 2.2× more often (pitty/README.md)
  const loaded = useRef(false);
  useEffect(() => {
    setOpts((o) => ({ ...o, ...load<Partial<Options>>("thaislm.opts.v3", {}) }));     // v3: earlier saved settings (full vocabulary …) reset
    setEndMs(load("thaislm.endMs", 1500)); setAutoLight(load("thaislm.autoLight", false));
    { const p = load<unknown>("thaislm.pronoun", DEFAULT_PRONOUN); setPronounState(isPronoun(p) ? p : DEFAULT_PRONOUN); }
    loaded.current = true;
  }, []);
  useEffect(() => { if (loaded.current) save("thaislm.opts.v3", opts); }, [opts]);
  useEffect(() => { if (loaded.current) save("thaislm.endMs", endMs); }, [endMs]);
  useEffect(() => { if (loaded.current) save("thaislm.autoLight", autoLight); }, [autoLight]);
  return { opts, setOpts, endMs, setEndMs, autoLight, setAutoLight, pronoun, setPronoun };
}
export type SignSettings = ReturnType<typeof useSignSettings>;

/** Number of words the user taught (personal sign memory) — refreshed when a word is saved. */
export function useMySignCount() {
  const [n, setN] = useState(0);
  const refresh = useCallback(() => setN(Object.keys(signWords()).length), []);
  useEffect(() => {
    refresh();
    window.addEventListener("thaislm:mysigns", refresh);
    window.addEventListener("storage", refresh);
    return () => { window.removeEventListener("thaislm:mysigns", refresh); window.removeEventListener("storage", refresh); };
  }, [refresh]);
  return n;
}
/** Tell every screen that the personal sign memory changed. */
export const signsChanged = () => window.dispatchEvent(new Event("thaislm:mysigns"));

export function useSignEngine(settings: SignSettings, onResult?: (r: TranslateResult) => void) {
  const { opts, endMs, autoLight, pronoun } = settings;
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const detRef = useRef<Detector | null>(null);
  const delegateRef = useRef<Delegate>("GPU");
  const genRef = useRef(0);                                       // the camera loop that is current (a loop from before a close / re-open stops itself)
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const framesRef = useRef<LmFrame[]>([]);
  const statusRef = useRef<Status>("idle");
  const modeRef = useRef<Mode>("manual");
  const live = useRef({ state: "waiting" as "waiting" | "signing", pre: [] as LmFrame[], utt: [] as LmFrame[], upSince: 0, lastUp: 0, lastReal: 0, start: 0 });
  const fpsRef = useRef({ n: 0, t: 0 });
  const errRef = useRef({ n: 0, switching: false });
  const restRef = useRef<number[][]>([]);
  const partsRef = useRef({ t: 0 });
  const normRef = useRef<Normalizer | null>(null);
  const emoRef = useRef(new EmotionMeter());
  const exprRef = useRef(new ExpressionModel());
  const lastEmoRef = useRef<Emotion | undefined>(undefined);
  // Boom's live diagnostics (URL flags): ?perf=nofx skips face expressions in live mode (FPS A/B test);
  // ?faceEvery=N updates the expression label every N frames (default 3).
  const perfNoFxRef = useRef(false);
  const faceEveryRef = useRef(3);
  const expressionFrameRef = useRef(0);
  // v10: live mode also streams each utterance to /api/v1/live, so its words appear while signing (?stream=0 turns it off);
  // the full result (sentence, face, speech) still comes from the request sent when the hands go down.
  const streamOnRef = useRef(true);                // live words on again (v10 look); the server reads v9's settings — no "stream" block in spotting.json → lookahead 0.8 s
  const liveWsRef = useRef<LiveSocket | null>(null);
  const specOnRef = useRef(true);
  const specRef = useRef<{ lastUp: number; baseline: number[] | null; ctrl: AbortController; p: Promise<TranslateResult>; n: number; tLast: number } | null>(null);
  const prefetchRef = useRef<{ key: string; p: Promise<ArrayBuffer> } | null>(null);
  const manualPendRef = useRef<{ frames: LmFrame[]; t1: number } | null>(null);          // Start–Stop: stopped, the early request not sent yet
  const manualSpecRef = useRef<{ frames: LmFrame[]; key: string; baseline: number[] | null; ctrl: AbortController; p: Promise<TranslateResult> } | null>(null);
  const onResultRef = useRef(onResult);
  onResultRef.current = onResult;

  const [status, setStatus] = useState<Status>("idle");
  const [mode, setModeState] = useState<Mode>("manual");
  const [nFrames, setNFrames] = useState(0);
  const [fps, setFps] = useState(0);
  const [delegate, setDelegate] = useState<Delegate | "">("");
  const [seen, setSeen] = useState(parts(null));
  const [exposure, setExposure] = useState("");
  const [tone, setTone] = useState<Tone>({ brightness: 1, contrast: 1 });
  const [liveState, setLiveState] = useState<LiveState>("waiting");
  const [liveNote, setLiveNote] = useState("");
  const [handsLost, setHandsLost] = useState(false);                // signing, but the camera has not seen a hand for a moment: the live words wait
  const handHistRef = useRef<boolean[]>([]);
  // framing check (lib/holistic handScale): the last ~2 s of hand sizes; "close" = most hands are bigger than the sign model ever saw
  const [framing, setFraming] = useState<"" | "close">("");
  const scaleRef = useRef<{ t: number; big: boolean }[]>([]);
  const framingRef = useRef<"" | "close">("");
  const [liveWords, setLiveWords] = useState<LiveWords | null>(null);
  const [speaking, setSpeaking] = useState("");
  const [vocab, setVocab] = useState<string[]>([]);
  const [camSize, setCamSize] = useState<[number, number]>([4, 3]);
  const [results, setResults] = useState<TranslateResult[]>([]);
  const resultSeq = useRef(0);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [apiDown, setApiDown] = useState(false);
  const handsLostRef = useRef(false);
  const optsRef = useRef(opts);
  optsRef.current = opts;
  const pronounRef = useRef(pronoun);
  pronounRef.current = pronoun;
  const endRef = useRef(endMs);
  endRef.current = endMs;
  const autoLightRef = useRef(autoLight);
  autoLightRef.current = autoLight;

  const set = (s: Status) => { statusRef.current = s; setStatus(s); };

  useEffect(() => {
    preloadDetector();                                     // MediaPipe starts loading now (in a worker: the page stays usable), not when the camera button is pressed
    const q = new URLSearchParams(window.location.search);
    perfNoFxRef.current = q.get("perf") === "nofx";
    faceEveryRef.current = parseFaceEvery(q.get("faceEvery"));
    streamOnRef.current = q.get("stream") !== "0";
    specOnRef.current = q.get("spec") !== "0";
    const ex = exprRef.current;
    // The server may still be starting (docker compose opens the site before the back ends are up): ask again every few seconds until it
    // answers, then fetch the vocabulary and the expression model — nothing needs a page reload.
    let stop = false, timer = 0, late = 0;
    const probe = (n: number) => info().then((m) => {
      if (stop) return;
      setModel(m); setApiDown(false); applyLiveRules((m as ModelInfo).live);
      vocabList().then((v) => { if (!stop) setVocab(v); }).catch(() => { if (!stop) setVocab([]); });
      late = window.setTimeout(() => ex.load(), 2500);       // the expression model after it (small; not competing with MediaPipe)
    }).catch(() => {
      if (stop) return;
      setModel(null); setApiDown(true);
      timer = window.setTimeout(() => probe(n + 1), Math.min(5000, 1500 + n * 500));
    });
    probe(0);
    return () => { stop = true; window.clearTimeout(timer); window.clearTimeout(late); };
  }, []);
  useEffect(() => { if (normRef.current) normRef.current.enabled = autoLight; }, [autoLight]);

  /** Speak a result: exactly the text the screen shows at the current filter (words below it are a pause, never a guess), in the chosen
   *  voice. Without `force` (a fresh result) the audio the server attached is played; the ฟังเสียง buttons pass force and always re-say it. */
  const say = useCallback(async (r: TranslateResult, force = false) => {
    const o = optsRef.current;
    if (!force && o.speak === "off") return;
    const text = spokenText(r, o.minP ?? DEFAULT_OPTS.minP, pronounRef.current);      // the joined sentence (Sentence Adjusted), user's pronoun + edit
    if (!sayable(text)) {
      if (force) setError("ไม่มีคำที่ออกเสียงได้ที่ threshold นี้ — ลองเลือก threshold ที่ต่ำลง");
      return;
    }
    if (force) { unlockAudio(); setError(""); }
    setSpeaking(text);
    try {
      const key = JSON.stringify([text, o.voice ?? "male", r.speak_emotion ?? null, r.speak_intensity ?? null]);
      const pf = prefetchRef.current; prefetchRef.current = null;
      const bytes = !force && r.audio_wav_b64 ? b64ToBytes(r.audio_wav_b64)
        : !force && pf && pf.key === key ? await pf.p.catch(() => speak(text, o.voice ?? "male", r.speak_emotion, r.speak_intensity))
        : await speak(text, o.voice ?? "male", r.speak_emotion, r.speak_intensity);
      await playWav(bytes, () => lat("audioStart"));
    } catch (e) { setError(`เล่นเสียงไม่ได้ (${(e as Error).message}) — กดปุ่ม “ฟังเสียง” อีกครั้ง`); }
    finally { setSpeaking(""); }
  }, []);

  /** The streamed words of the last utterance are no longer shown (its full result arrived, it was skipped, or live mode ended) —
   *  unless the next utterance is already being signed: then its own stream stays. */
  const dropLive = useCallback(() => {
    if (live.current.state === "signing") return;
    liveWsRef.current?.close(); liveWsRef.current = null; setLiveWords(null);
  }, []);

  const handle = useCallback(async (r: TranslateResult) => {
    dropLive();
    r = { ...r, uid: ++resultSeq.current };        // a stable key: each card keeps its own taught words when a new result is prepended
    setResults((prev) => [r, ...prev].slice(0, 12));
    lat("result");
    onResultRef.current?.(r);
    resultTap.fn?.("result", r);
    await say(r);
  }, [say, dropLive]);

  /** Input checks shared by manual / live; returns an error text, or "" when the frames can hold a sign. */
  const check = (frames: LmFrame[], source: "manual" | "live") => {
    const ms = durMs(frames);
    const withHands = frames.filter((f) => f.lh.length || f.rh.length).length;
    if (source === "live") {
      let upMs = 0;
      for (let i = 1; i < frames.length; i++) if (handsUp(frames[i])) upMs += frames[i].t - frames[i - 1].t;
      return ms < LIVE_MIN_MS || upMs < LIVE_MIN_UP_MS || withHands < 3 ? `ข้ามการขยับสั้น ๆ (${(ms / 1000).toFixed(1)} วิ) — ไม่ใช่ท่าภาษามือ` : "";
    }
    if (!frames.length) return "ไม่ได้รับจุด landmark เลย — MediaPipe ยังไม่ทำงาน";
    if (ms < MIN_SIGN_MS) return `บันทึกได้แค่ ${(ms / 1000).toFixed(1)} วินาที (${frames.length} เฟรม) — ทำท่าอย่างน้อย ${MIN_SIGN_MS / 1000} วินาที`;
    if (!withHands) return "ไม่เห็นมือในช่วงที่บันทึก — ยกมือให้อยู่ในกรอบกล้อง";
    return "";
  };

  const request = useCallback((frames: LmFrame[], w: number, h: number, onProgress: (x: Progress) => void, signal?: AbortSignal,
    capturePerf?: CapturePerf, faceCrops?: FaceCrop[]) => {
    const rest = restRef.current;
    return translateFramesStream(frames, w, h, optsRef.current, onProgress, rest.length >= 10 ? median(rest) : null, signal, capturePerf, faceCrops);
  }, []);

  /** frames → server (progress streamed back) → result + speech. */
  const send = useCallback(async (frames: LmFrame[], w: number, h: number, source: "manual" | "live", early?: Promise<TranslateResult>) => {
    const why = check(frames, source);
    if (why) { if (source === "live") { setLiveNote(why); dropLive(); } else setError(why); return false; }
    setError(""); setLiveNote("");
    try {
      const duration = durMs(frames);
      const capturePerf: CapturePerf | undefined = source === "live" ? {      // live only: the server logs these with the request
        mode: perfNoFxRef.current ? "nofx" : "default",
        fps: duration > 0 ? (frames.length - 1) * 1000 / duration : undefined,
        face_every: faceEveryRef.current,
      } : undefined;
      const faceCrops = frames.length ? exprRef.current.takeCrops(frames[0].t, frames[frames.length - 1].t) : [];     // face branch: its own pictures, its own field
      let r: TranslateResult | undefined;
      if (early) { setProgress({ stage: "spotting", p: 0.5 }); try { r = await early; } catch { r = undefined; } }      // the same request, sent early
      if (!r) r = await request(frames, w, h, setProgress, undefined, capturePerf, faceCrops);
      setProgress({ stage: "done", p: 1 });
      await handle(r);                         // unsure signs are shown as [?] (no guessed word) so the user can teach them
    } catch (e) { setError(`ประมวลผลไม่สำเร็จ: ${(e as Error).message}`); }
    finally { setTimeout(() => setProgress(null), 600); }
    return true;
  }, [handle, request, dropLive]);

  const dropSpec = useCallback(() => { if (specRef.current) liveWsRef.current?.resume(); specRef.current?.ctrl.abort(); specRef.current = null; }, []);

  /** The live request, sent early (see SPEC_AFTER_MS): exactly the frames / options the end of the sentence would send. */
  const startSpec = useCallback((utt: LmFrame[], lastUp: number, w: number, h: number) => {
    const frames = utt.filter((x) => x.t <= lastUp + LIVE.tail);
    if (check(frames, "live")) return;
    const rest = restRef.current, baseline = rest.length >= 10 ? median(rest) : null;
    const duration = durMs(frames);
    const capturePerf: CapturePerf = { mode: perfNoFxRef.current ? "nofx" : "default", fps: duration > 0 ? (frames.length - 1) * 1000 / duration : undefined, face_every: faceEveryRef.current };
    const faceCrops = frames.length ? exprRef.current.takeCrops(frames[0].t, frames[frames.length - 1].t) : [];
    const ctrl = new AbortController();
    const p = translateFramesStream(frames, w, h, optsRef.current, () => {}, baseline, ctrl.signal, capturePerf, faceCrops);
    p.catch(() => {});
    specRef.current = { lastUp, baseline, ctrl, p, n: frames.length, tLast: frames.length ? frames[frames.length - 1].t : 0 };
    liveWsRef.current?.pause();                 // the live stream would only compete with this request for the CPU (hands are down: it has nothing new to read)
    lat("specStart");
    prefetchVoice(p, ctrl);
  }, []);

  /** The voice of an early result, fetched as soon as the result is in (the same audio request say() would send — only earlier). */
  function prefetchVoice(p: Promise<TranslateResult>, ctrl: AbortController) {
    if (optsRef.current.speak !== "off") warmVoice();     // the voice is ~0.6 s away: wake the GPU now (timing only, the audio is unchanged)
    p.then((r) => {
      lat("specDone");
      const o = optsRef.current;
      if (ctrl.signal.aborted || o.speak === "off") return;
      const text = spokenText(r, o.minP ?? DEFAULT_OPTS.minP, pronounRef.current);
      if (!sayable(text)) return;
      const pp = speak(text, o.voice ?? "male", r.speak_emotion, r.speak_intensity);
      pp.catch(() => {});
      prefetchRef.current = { key: JSON.stringify([text, o.voice ?? "male", r.speak_emotion ?? null, r.speak_intensity ?? null]), p: pp };
    }).catch(() => {});
  }

  /** Start–Stop: everything of the request except the landmark frames and the resting-face baseline (those are compared on their own). */
  const manualKey = (w: number, h: number, crops: FaceCrop[]) => JSON.stringify(translateBody([], w, h, optsRef.current, null, undefined, crops));

  const dropManualSpec = useCallback(() => { manualPendRef.current = null; manualSpecRef.current?.ctrl.abort(); manualSpecRef.current = null; }, []);

  /** Start–Stop: the request of a finished recording, sent before the "แปลท่าที่บันทึก" button (exactly what process() would send now). */
  const startManualSpec = useCallback((frames: LmFrame[], w: number, h: number) => {
    if (check(frames, "manual")) return;                          // process() shows the reason itself
    const crops = exprRef.current.takeCrops(frames[0].t, frames[frames.length - 1].t);
    const rest = restRef.current, baseline = rest.length >= 10 ? median(rest) : null;
    const ctrl = new AbortController();
    const p = translateFramesStream(frames, w, h, optsRef.current, () => {}, baseline, ctrl.signal, undefined, crops);
    p.catch(() => {});
    manualSpecRef.current = { frames, key: manualKey(w, h, crops), baseline, ctrl, p };
    lat("specStart");
    prefetchVoice(p, ctrl);
  }, []);   // eslint-disable-line react-hooks/exhaustive-deps

  const switchToCpu = useCallback(async () => {
    if (errRef.current.switching) return;
    errRef.current.switching = true;
    try {
      const old = detRef.current;
      const d = await createDetector("CPU");
      replaceDetector(d);                                  // the shared one failed on this machine: every screen uses the CPU one now
      detRef.current = d; delegateRef.current = d.delegate; setDelegate(d.delegate);
      old?.close();
    } catch (e) { setError(`MediaPipe ใช้งานไม่ได้: ${(e as Error).message}`); }
    finally { errRef.current = { n: 0, switching: false }; }
  }, []);

  // One frame at a time: snapshot → worker → landmarks → everything below (as before). The next frame is requested when this one is done,
  // so a slow machine simply runs at a lower frame rate instead of piling frames up.
  const loop = useCallback(async () => {
    const gen = genRef.current;
    try {
      const v = videoRef.current, c = canvasRef.current, det = detRef.current;
      if (!(v && c && det && v.readyState >= 2)) return;
      const t = performance.now();
      if (specOnRef.current) {                             // latency opt3: early requests leave before this frame's MediaPipe pass (see MANUAL_CROP_MS)
        const L = live.current;
        if (modeRef.current === "live" && (statusRef.current === "camera" || statusRef.current === "processing") && L.state === "signing" && !specRef.current
          && t - L.lastUp > Math.max(SPEC_AFTER_MS, LIVE.tail) && t - L.start < LIVE_MAX_MS) startSpec(L.utt, L.lastUp, v.videoWidth, v.videoHeight);
        const mp = manualPendRef.current;
        if (mp && statusRef.current === "recorded" && t > mp.t1 + MANUAL_CROP_MS) { manualPendRef.current = null; startManualSpec(mp.frames, v.videoWidth, v.videoHeight); }
      }
      let f: LmFrame | null = null;
      if (!normRef.current) { normRef.current = new Normalizer(); normRef.current.enabled = autoLightRef.current; }
      const N = normRef.current;
      let src: HTMLVideoElement | HTMLCanvasElement = v;
      try {
        src = N.frame(v, t);
        const skipLiveFace = perfNoFxRef.current && modeRef.current === "live";
        f = await det.detect(src, t, !skipLiveFace);       // expressions (blendshapes) every 8th frame on the CPU, decided inside the detector
        errRef.current.n = 0;
        if (skipLiveFace && f) f.bs = [];
        if (gen !== genRef.current) return;                // the camera was closed / re-opened while this frame was being read
      } catch {                                    // a frame failed (e.g. the GPU path) — never stop the loop; move to the CPU after a few
        if (++errRef.current.n >= 3 && delegateRef.current !== "CPU") switchToCpu();
        return;
      }
      const ctx = c.getContext("2d");
      // live expression: the trained expression model on the face crop; blendshape rules only if it could not load. Held between updates.
      if (perfNoFxRef.current && modeRef.current === "live") {
        lastEmoRef.current = undefined;
      } else if (f && f.face.length) {
        if (expressionFrameRef.current++ % faceEveryRef.current === 0) {
          const m = exprRef.current.failed ? null : exprRef.current.update(src, c.width, c.height, f.face, t, [f.lh, f.rh]);
          if (m) lastEmoRef.current = m;
          else if (f.bs.length >= 52) lastEmoRef.current = emoRef.current.update(f.bs);
        }
      } else if (f) { lastEmoRef.current = undefined; exprRef.current.reset(); }
      if (ctx) draw(ctx, f, c.width, c.height, statusRef.current === "recording" || live.current.state === "signing", lastEmoRef.current);
      if (t - partsRef.current.t > 250) {
        partsRef.current.t = t; setSeen(parts(f));
        const e = N.exp;
        setExposure(N.enabled && e.active ? `${e.label} (ความสว่างเดิม ${Math.round(e.mean * 100)}%)` : "");
        setTone(N.enabled ? N.tone : { brightness: 1, contrast: 1 });
      }
      if (!f) return;
      frameTap.fn?.(f, live.current.state);
      const fr = fpsRef.current; fr.n++;
      if (t - fr.t > 1000) { setFps(Math.round((fr.n * 1000) / (t - fr.t))); fr.n = 0; fr.t = t; }
      {
        // > 60 % of the last 2 s of hand frames bigger than the sign model's 99th percentile → "too close" (on the 597 recorded requests: 2 of the 228
        // normal-framing test videos ever show it, the user's hands-toward-the-lens test shows it 67 % of the time). A hint only — nothing is blocked.
        const S = scaleRef.current;
        const r = handScale(f, v.videoWidth || 1280, v.videoHeight || 720);
        if (r.length) S.push({ t, big: Math.max(...r) > FRAMING_P99 });
        while (S.length && t - S[0].t > 2000) S.shift();
        const fr: "" | "close" = S.length >= 10 && S.filter((x) => x.big).length / S.length > 0.6 ? "close" : "";
        if (fr !== framingRef.current) { framingRef.current = fr; setFraming(fr); }
      }
      const up = handsUp(f);
      if (!up && f.bs.length >= 52 && statusRef.current !== "recording") {          // resting face, for the question cue
        restRef.current.push(f.bs); if (restRef.current.length > BASELINE_FRAMES) restRef.current.shift();
      }
      if (statusRef.current === "recording") { framesRef.current.push(f); if (framesRef.current.length % 5 === 0) setNFrames(framesRef.current.length); }
      if (modeRef.current === "live" && (statusRef.current === "camera" || statusRef.current === "processing")) {
        const L = live.current;
        if (L.state === "waiting") {
          L.pre.push(f); while (L.pre.length && t - L.pre[0].t > LIVE.preroll) L.pre.shift();
          if (handsRaised(f)) { if (!L.upSince) L.upSince = t; } else L.upSince = 0;      // starts only on a real, raised hand (not the body's wrist guess)
          if (L.upSince && t - L.upSince >= LIVE_UP_MS) {
            L.state = "signing"; L.utt = [...L.pre]; L.start = t; L.lastUp = t; L.lastReal = t; setLiveState("signing"); setLiveNote("");
            if (streamOnRef.current) {
              liveWsRef.current?.close();
              const ws: LiveSocket = openLive(v.videoWidth, v.videoHeight, optsRef.current, (w) => { if (liveWsRef.current === ws) setLiveWords(w); });
              liveWsRef.current = ws; setLiveWords({ confirmed: [], partial: [], final: false });
              L.utt.forEach((x) => ws.add(x));
            }
          }
        } else {
          L.utt.push(f);
          liveWsRef.current?.add(f);
          { const h = handHistRef.current; h.push(f.lh.length === 21 || f.rh.length === 21); if (h.length > 12) h.shift();       // ≈ 1 s
            const lost = h.length >= 8 && h.filter(Boolean).length < 2; if (lost !== handsLostRef.current) { handsLostRef.current = lost; setHandsLost(lost); } }
          const real = handsUpReal(f);
          if (real) L.lastReal = t;
          const upEff = LIVE.wristGrace ? (real || (up && t - L.lastReal <= LIVE.wristGrace)) : up;
          if (upEff) { L.lastUp = t; if (specRef.current) dropSpec(); }                 // the hands came back: the early request is for a sentence that is not over
          else if (specOnRef.current && !specRef.current && t - L.lastUp >= Math.max(SPEC_AFTER_MS, LIVE.tail) && t - L.start < LIVE_MAX_MS) startSpec(L.utt, L.lastUp, v.videoWidth, v.videoHeight);
          if (t - L.lastUp >= endRef.current || t - L.start >= LIVE_MAX_MS) {
            let frames = L.utt.filter((x) => x.t <= L.lastUp + LIVE.tail);
            if (LIVE.capCut && t - L.start >= LIVE_MAX_MS && t - L.lastUp < endRef.current) {    // cap: cut at the longest hands-down gap of the last 5 s
              let best = 0, cur = 0, cutT = -1;
              for (const x of L.utt) { if (x.t < t - 5000) continue; cur = handsUp(x) ? 0 : cur + 1; if (cur > best) { best = cur; cutT = x.t; } }
              if (cutT > 0) frames = L.utt.filter((x) => x.t <= cutT);
            }
            const spec = specRef.current; specRef.current = null;
            const restNow = restRef.current, baseNow = restNow.length >= 10 ? median(restNow) : null;
            const early0 = spec && spec.lastUp === L.lastUp && !spec.ctrl.signal.aborted && sameBaseline(spec.baseline, baseNow) && spec.n === frames.length ? spec.p : undefined;
            const early = early0;
            if (spec && !early) spec.ctrl.abort();
            lat("handsDown", L.lastUp); lat("end");
            if (early && spec) {                                                         // the early request must hold exactly the frames the end would send
              const same = spec.n === frames.length && spec.tLast === (frames.length ? frames[frames.length - 1].t : 0);
              lat(same ? "endUsesEarly" : "earlyFramesDiffer");
            }
            L.state = "waiting"; L.pre = []; L.utt = []; L.upSince = 0;
            setLiveState("processing");
            liveWsRef.current?.end();
            send(frames, v.videoWidth, v.videoHeight, "live", early).finally(() => setLiveState(live.current.state));
          }
        }
      }
    } finally {
      if (gen === genRef.current && streamRef.current) rafRef.current = requestAnimationFrame(loop);
    }
  }, [send, switchToCpu, dropSpec, startSpec, startManualSpec]);

  const opening = useRef<Promise<boolean> | null>(null);
  const openCamera = useCallback(async () => {
    unlockAudio();
    if (streamRef.current) return true;
    if (opening.current) return opening.current;            // already opening (e.g. two quick clicks): one camera stream only
    opening.current = openNow().finally(() => { opening.current = null; });
    return opening.current;

  async function openNow() {
    setError(""); set("loading");
    try {
      if (!detRef.current) {
        const det = await getDetector();                    // usually ready already: preloaded when the screen opened
        detRef.current = det; delegateRef.current = det.delegate; setDelegate(det.delegate);
        exprRef.current.load();                               // in the background: the label falls back to blendshapes until it is ready
      }
      const s = await openWidestCamera();
      streamRef.current = s;
      const v = videoRef.current!;
      v.srcObject = s; await v.play();
      const c = canvasRef.current!; c.width = v.videoWidth; c.height = v.videoHeight;
      setCamSize([v.videoWidth, v.videoHeight]);          // the stage takes the camera's own shape (4:3 sensors show their full height)
      set("camera");
      expressionFrameRef.current = 0;
      cancelAnimationFrame(rafRef.current); genRef.current++; rafRef.current = requestAnimationFrame(loop);
      return true;
    } catch (e) { setError(`เปิดกล้องไม่ได้: ${(e as Error).message}`); set("idle"); return false; }
  }
  }, [loop]);

  const closeCamera = useCallback(() => {
    dropSpec(); dropManualSpec(); cancelAnimationFrame(rafRef.current); genRef.current++;
    streamRef.current?.getTracks().forEach((t) => t.stop()); streamRef.current = null;
    const L = live.current; L.state = "waiting"; L.pre = []; L.utt = []; L.upSince = 0;
    dropLive();
    setLiveState("waiting"); setSeen(parts(null)); set("idle");
  }, [dropLive, dropSpec, dropManualSpec]);
  useEffect(() => () => closeCamera(), [closeCamera]);

  const setMode = useCallback((m: Mode) => {
    unlockAudio();
    modeRef.current = m; setModeState(m);
    if (m === "live" && statusRef.current === "recording") set("camera");
    if (m === "manual") { const L = live.current; L.state = "waiting"; L.pre = []; L.utt = []; L.upSince = 0; setLiveState("waiting"); dropLive(); }
  }, [dropLive]);

  /** Live mode on: the camera opens (if needed) and every hands-up … hands-down becomes a sentence. */
  const startLive = useCallback(async () => { setMode("live"); return openCamera(); }, [openCamera, setMode]);
  const stopLive = useCallback(() => setMode("manual"), [setMode]);

  const startRec = () => { unlockAudio(); dropManualSpec(); framesRef.current = []; setNFrames(0); setError(""); set("recording"); };
  const stopRec = () => {
    const fr = framesRef.current;
    setNFrames(fr.length); set("recorded");
    dropManualSpec();
    if (specOnRef.current && fr.length) manualPendRef.current = { frames: fr, t1: fr[fr.length - 1].t };     // sent by the camera loop (startManualSpec)
  };
  const process = async () => {
    unlockAudio();
    const v = videoRef.current!;
    const frames = framesRef.current;
    set("processing");
    manualPendRef.current = null;
    const ms = manualSpecRef.current; manualSpecRef.current = null;
    let early: Promise<TranslateResult> | undefined;
    if (ms && !ms.ctrl.signal.aborted && ms.frames === frames && frames.length) {      // the early request must be exactly the one sent now
      const rest = restRef.current, baseNow = rest.length >= 10 ? median(rest) : null;
      const same = sameBaseline(ms.baseline, baseNow) && ms.key === manualKey(v.videoWidth, v.videoHeight, exprRef.current.takeCrops(frames[0].t, frames[frames.length - 1].t));
      lat(same ? "endUsesEarly" : "earlyFramesDiffer");
      if (same) early = ms.p;
    }
    if (ms && !early) ms.ctrl.abort();
    lat("end");
    await send(frames, v.videoWidth, v.videoHeight, "manual", early);
    set(streamRef.current ? "camera" : "idle");
  };

  /** The user's word edit of one result card (“ปรับ”): stored on the result, so its sentence and its voice follow it (null = back to the system's). */
  const adjust = useCallback((uid: number | undefined, edit: WordEdit | null) => {
    setResults((prev) => prev.map((x) => (x.uid === uid ? { ...x, edit: edit ?? undefined } : x)));
  }, []);

  const camOn = status === "camera" || status === "recording" || status === "recorded" || (status === "processing" && !!streamRef.current);

  return {
    videoRef, canvasRef, status, mode, setMode, liveState, liveNote, liveWords, handsLost, framing, nFrames, fps, delegate, seen, exposure, tone, camSize,
    speaking, vocab, results, error, setError, progress, model, apiDown, camOn, autoLight, minP: opts.minP ?? DEFAULT_OPTS.minP,
    openCamera, closeCamera, startLive, stopLive, startRec, stopRec, process, say, adjust, pronoun,
  };
}
export type SignEngine = ReturnType<typeof useSignEngine>;
