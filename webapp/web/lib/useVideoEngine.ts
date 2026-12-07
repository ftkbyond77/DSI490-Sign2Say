"use client";
// The video-file engine of /video (แปลวิดีโอ). The uploaded clip PLAYS with the landmark overlay — the same extractor as the camera (the shared
// detector: same MediaPipe set-up, same hand fill, same expression crops) reads each frame the video shows — so the landmarks are ready when
// the clip ends, and the request is built with the model's live-mode rules (lib/useSignEngine.ts): frames from the first raised hand minus the
// pre-roll to the last hands-up plus the tail. Like live mode it is sent EARLY (the hands have been down for the tail and the clip is still
// playing its resting end); if the hands come back up the early request is dropped and the final one is sent at the end. The words / sentence
// are those of the same request either way; nothing is shown before the clip is over.
//
// Before (the old upload path in useSignEngine.onFile): a second, CPU-only detector, a seek + detect per 1/25 s frame (~0.2-0.3 s each, i.e. a
// 6 s clip waited ~30 s before the server was even asked), no expression crops (no face class), and the whole clip including the resting
// start / end, unlike every camera request.
import { useCallback, useEffect, useRef, useState } from "react";
import { ExpressionModel } from "@/lib/expression";
import { friendlyError } from "@/lib/errors";
import { drawV2, EmotionMeter, handsRaised, handsUp, handsUpReal, Normalizer, parts, type Emotion, type LmFrame } from "@/lib/holistic";
import { createDetector, getDetector, preloadDetector, replaceDetector, type Detector } from "@/lib/detector";
import { info, speak, translateFramesStream, translateVideoOnServerStream, vocabList, warmVoice, type Progress, type TranslateResult } from "@/lib/api";
import { b64ToBytes, playWav, unlockAudio } from "@/lib/audio";
import { sayable } from "@/lib/shown";
import { spokenText, type WordEdit } from "@/lib/sentence";
import { DEFAULT_OPTS, type LiveRules, type ModelInfo, type SignSettings } from "@/lib/useSignEngine";

export type VideoPhase = "empty" | "loading" | "extracting" | "processing" | "done" | "error";
/** A result of a video, with where its first frame sits in the clip (segment times t0 / t1 are relative to it). */
export type VideoResult = TranslateResult & { offset_s: number; wait_ms?: number; extract_ms?: number; frames_n?: number; early?: boolean; server?: boolean };

const MAX_FRAMES = 1500;            // sign-api MAX_FRAMES (25 fps × 60 s)
const FACE_EVERY = 3;               // the live default (?faceEvery): the expression label / crops every 3rd analysed frame
const SPEC_AFTER_MS = 500;          // as live mode: the early request at least this long after the hands went down
// Sampling: the first play reads ≥ 15 frames per second of VIDEO — more than live mode's own camera rate on a GPU+CPU laptop (~12 fps). Measured in real
// Chrome on 8 test clips: 12 fps gave the same words with the same or higher confidence as 25 fps (the old upload path's rate) at half the time.
// playbackRate = detector fps / 15: up to ×2 on a fast machine, slower than real time (never below ×0.15) on a slow one — frames are never skipped
// below that rate.
let TARGET_FPS = 15;                // ?vfps=N (5–30) overrides it (diagnostic A/B)
const MAX_RATE = 2;
const median = (rows: number[][]) => rows[0].map((_, j) => { const v = rows.map((r) => r[j]).sort((a, b) => a - b); return v[v.length >> 1]; });

/** The utterance frames of a clip by the model's live rules: first raised hand − preroll … last hands-up + tail (the whole clip when no hand is raised). */
function utterance(frames: LmFrame[], R: Required<Pick<LiveRules, "preroll_ms" | "tail_ms" | "wrist_grace_ms">>) {
  let first = -1, lastUp = -1, lastReal = -1e9;
  for (const f of frames) {
    if (first < 0 && handsRaised(f)) first = f.t;
    if (first < 0) continue;
    const real = handsUpReal(f);
    if (real) lastReal = f.t;
    const up = R.wrist_grace_ms ? (real || (handsUp(f) && f.t - lastReal <= R.wrist_grace_ms)) : handsUp(f);
    if (up) lastUp = f.t;
  }
  if (first < 0) return { frames, lastUp: -1 };
  const t0 = first - R.preroll_ms, t1 = Math.max(lastUp, first) + R.tail_ms;
  return { frames: frames.filter((f) => f.t >= t0 && f.t <= t1), lastUp: Math.max(lastUp, first) };
}

/** Play speed that lets a detector of `ms` per frame read TARGET_FPS frames per second of video (15 % margin). */
const rateFor = (ms: number) => Math.round(Math.max(0.15, Math.min(MAX_RATE, 1000 / (TARGET_FPS * ms * 1.15))) * 20) / 20;

/** Even thinning to the server's frame cap (the server resamples to 25 fps by the timestamps anyway). */
function cap(frames: LmFrame[]) {
  if (frames.length <= MAX_FRAMES) return frames;
  const k = frames.length / MAX_FRAMES;
  return Array.from({ length: MAX_FRAMES }, (_, i) => frames[Math.floor(i * k)]);
}

export function useVideoEngine(settings: SignSettings) {
  const { opts, autoLight, pronoun } = settings;
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const detRef = useRef<Detector | null>(null);
  const urlRef = useRef<string>("");
  const fileRef = useRef<File | null>(null);
  const genRef = useRef(0);                      // the current play run (a callback of an older run stops itself)
  const busyRef = useRef(false);                 // one frame in the detector at a time (a slow machine reads fewer frames, as the camera does)
  const busyP = useRef<Promise<void>>(Promise.resolve());
  const collectRef = useRef(false);              // the first full play collects frames; replays only draw the overlay
  const framesRef = useRef<LmFrame[]>([]);
  const errRef = useRef(0);
  const exprRef = useRef<ExpressionModel | null>(null);
  const emoRef = useRef(new EmotionMeter());
  const lastEmoRef = useRef<Emotion | undefined>(undefined);
  const nRef = useRef(0);
  const normRef = useRef<Normalizer | null>(null);
  const rulesRef = useRef({ preroll_ms: 500, tail_ms: 400, wrist_grace_ms: 0 });
  const specRef = useRef<{ lastUp: number; n: number; tLast: number; ctrl: AbortController; p: Promise<TranslateResult> } | null>(null);
  const prefetchRef = useRef<{ key: string; p: Promise<ArrayBuffer> } | null>(null);
  const timeRef = useRef({ start: 0, ended: 0 });
  const stopAtRef = useRef<number | null>(null);
  const seqRef = useRef(0);
  const optsRef = useRef(opts); optsRef.current = opts;
  const pronounRef = useRef(pronoun); pronounRef.current = pronoun;
  const autoLightRef = useRef(autoLight); autoLightRef.current = autoLight;

  const [phase, setPhase] = useState<VideoPhase>("empty");
  const [fileName, setFileName] = useState("");
  const [url, setUrl] = useState("");
  const [size, setSize] = useState<[number, number]>([16, 9]);
  const [fps, setFps] = useState(0);
  const [nFrames, setNFrames] = useState(0);
  const [seen, setSeen] = useState(parts(null));
  const [progress, setProgress] = useState<Progress | null>(null);
  const [results, setResults] = useState<VideoResult[]>([]);
  const [error, setError] = useState("");
  const [decodeFailed, setDecodeFailed] = useState(false);
  const [speaking, setSpeaking] = useState("");
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [apiDown, setApiDown] = useState(false);
  const [vocab, setVocab] = useState<string[]>([]);
  const [delegate, setDelegate] = useState("");
  const [rate, setRate] = useState(1);
  const detMsRef = useRef(0);                    // detector time per frame (EMA, ms) → the play speed of the first play
  const warmRef = useRef(0);
  const fpsRef = useRef({ n: 0, t: 0 });
  const seenT = useRef(0);

  useEffect(() => {
    preloadDetector();
    const vf = Number(new URLSearchParams(window.location.search).get("vfps"));
    if (vf >= 5 && vf <= 30) TARGET_FPS = vf;
    let stop = false, timer = 0;
    const probe = (n: number) => info().then((m: ModelInfo) => {
      if (stop) return;
      setModel(m); setApiDown(false);
      const L = m.live;                                         // the model's live rules (v12: 1500 / 800 ms), v10 defaults otherwise
      rulesRef.current = { preroll_ms: L?.preroll_ms ?? 500, tail_ms: L?.tail_ms ?? 400, wrist_grace_ms: L?.wrist_grace_ms ?? 0 };
      vocabList().then((v) => { if (!stop) setVocab(v); }).catch(() => { if (!stop) setVocab([]); });
    }).catch(() => {
      if (stop) return;
      setModel(null); setApiDown(true);
      timer = window.setTimeout(() => probe(n + 1), Math.min(5000, 1500 + n * 500));
    });
    probe(0);
    return () => { stop = true; window.clearTimeout(timer); };
  }, []);
  useEffect(() => { if (normRef.current) normRef.current.enabled = autoLight; }, [autoLight]);

  /** Speak a result exactly as the screen shows it (the same rule as the camera screens). */
  const say = useCallback(async (r: TranslateResult, force = false) => {
    const o = optsRef.current;
    if (!force && o.speak === "off") return;
    const text = spokenText(r, o.minP ?? DEFAULT_OPTS.minP, pronounRef.current);
    if (!sayable(text)) { if (force) setError("ไม่มีคำที่ออกเสียงได้ที่ threshold นี้ — ลองเลือก threshold ที่ต่ำลง"); return; }
    if (force) { unlockAudio(); setError(""); }
    setSpeaking(text);
    try {
      const key = JSON.stringify([text, o.voice ?? "male", r.speak_emotion ?? null, r.speak_intensity ?? null]);
      const pf = prefetchRef.current; prefetchRef.current = null;
      const bytes = !force && r.audio_wav_b64 ? b64ToBytes(r.audio_wav_b64)
        : !force && pf && pf.key === key ? await pf.p.catch(() => speak(text, o.voice ?? "male", r.speak_emotion, r.speak_intensity))
        : await speak(text, o.voice ?? "male", r.speak_emotion, r.speak_intensity);
      await playWav(bytes);
    } catch (e) { setError(`เล่นเสียงไม่ได้ (${(e as Error).message}) — กดปุ่ม “ฟังเสียง” อีกครั้ง`); }
    finally { setSpeaking(""); }
  }, []);

  /** The request of an utterance (same body as the camera's), its expression crops included. */
  const request = useCallback((frames: LmFrame[], signal?: AbortSignal, onProgress: (x: Progress) => void = () => {}) => {
    const v = videoRef.current!;
    const rest = framesRef.current.filter((f) => !handsUp(f) && f.bs.length >= 52).slice(-75).map((f) => f.bs);    // resting face (question cue), as live
    const crops = frames.length && exprRef.current ? exprRef.current.takeCrops(frames[0].t, frames[frames.length - 1].t) : [];
    return translateFramesStream(frames, v.videoWidth, v.videoHeight, optsRef.current, onProgress, rest.length >= 10 ? median(rest) : null, signal, undefined, crops);
  }, []);

  const dropSpec = useCallback(() => { specRef.current?.ctrl.abort(); specRef.current = null; prefetchRef.current = null; }, []);

  /** Early request: the hands have been down for the tail while the clip still plays (see the header). */
  const maybeSpec = useCallback((tNow: number) => {
    const F = framesRef.current, R = rulesRef.current;
    const u = utterance(F, R);
    if (u.lastUp < 0) return;
    if (specRef.current) { if (specRef.current.lastUp !== u.lastUp) dropSpec(); else return; }        // the hands came back up: not over yet
    if (tNow - u.lastUp < Math.max(SPEC_AFTER_MS, R.tail_ms)) return;
    const frames = cap(u.frames);
    const ctrl = new AbortController();
    const p = request(frames, ctrl.signal);
    p.catch(() => {});
    specRef.current = { lastUp: u.lastUp, n: frames.length, tLast: frames.length ? frames[frames.length - 1].t : 0, ctrl, p };
    if (optsRef.current.speak !== "off") warmVoice();
    p.then((r) => {                                              // the voice of that answer, fetched early (used only if the answer is used)
      const o = optsRef.current;
      if (ctrl.signal.aborted || o.speak === "off") return;
      const text = spokenText(r, o.minP ?? DEFAULT_OPTS.minP, pronounRef.current);
      if (!sayable(text)) return;
      const pp = speak(text, o.voice ?? "male", r.speak_emotion, r.speak_intensity); pp.catch(() => {});
      prefetchRef.current = { key: JSON.stringify([text, o.voice ?? "male", r.speak_emotion ?? null, r.speak_intensity ?? null]), p: pp };
    }).catch(() => {});
  }, [request, dropSpec]);

  const detector = useCallback(async () => {
    if (!detRef.current) { const d = await getDetector(); detRef.current = d; setDelegate(d.delegate); }
    return detRef.current;
  }, []);

  /** One video frame → landmarks → overlay (+ collected while the first play runs). */
  const readFrame = useCallback(async (gen: number, mediaMs: number) => {
    const v = videoRef.current, c = canvasRef.current, det = detRef.current;
    if (!v || !c || !det) return;
    if (!normRef.current) { normRef.current = new Normalizer(); normRef.current.enabled = autoLightRef.current; }
    const t = performance.now();
    const src = normRef.current.frame(v, t);
    let f: LmFrame | null;
    try {
      f = await det.detect(src, t, true); errRef.current = 0;
      const dt = Math.min(500, performance.now() - t);
      if (warmRef.current < 8) warmRef.current++;                   // the first frames after a (re)start are slow (shaders, caches; a cold page: seconds): not the machine's speed
      else detMsRef.current = detMsRef.current ? 0.8 * detMsRef.current + 0.2 * dt : dt;
      if (collectRef.current && detMsRef.current) {
        const want = rateFor(detMsRef.current);
        if (Math.abs(want - v.playbackRate) > 0.05) { v.playbackRate = want; setRate(Math.round(want * 100) / 100); }
      }
    }
    catch {
      if (++errRef.current >= 3 && det.delegate !== "CPU") {     // the GPU path failed on this machine: the CPU one, as the camera does
        errRef.current = 0;
        try { const d = await createDetector("CPU"); replaceDetector(d); detRef.current = d; setDelegate(d.delegate); det.close(); } catch { /* reported below */ }
      }
      return;
    }
    if (gen !== genRef.current) return;
    if (f && f.face.length) {
      if (nRef.current++ % FACE_EVERY === 0) {
        const ex = exprRef.current;
        const m = ex && !ex.failed ? ex.update(src, c.width, c.height, f.face, mediaMs, [f.lh, f.rh]) : null;
        if (m) lastEmoRef.current = m; else if (f.bs.length >= 52) lastEmoRef.current = emoRef.current.update(f.bs);
      }
    } else if (f) { lastEmoRef.current = undefined; }
    const ctx = c.getContext("2d");
    if (ctx) drawV2(ctx, f, c.width, c.height, !!f && handsUp(f), lastEmoRef.current, false);
    if (t - seenT.current > 250) { seenT.current = t; setSeen(parts(f)); }
    const fr = fpsRef.current; fr.n++;
    if (t - fr.t > 1000) { setFps(Math.round((fr.n * 1000) / (t - fr.t))); fr.n = 0; fr.t = t; }
    if (!f || !collectRef.current) return;
    framesRef.current.push({ ...f, t: mediaMs });
    if (framesRef.current.length % 5 === 0) {
      setNFrames(framesRef.current.length);
      setProgress({ stage: "browser", p: 0.6 * Math.min(1, v.currentTime / (v.duration || 1)) });
    }
    maybeSpec(mediaMs);
  }, [maybeSpec]);

  /** requestVideoFrameCallback loop of one play run (falls back to animation frames where it is missing). */
  const runLoop = useCallback((gen: number) => {
    const v = videoRef.current;
    if (!v) return;
    const rv = v as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, m: { mediaTime: number }) => void) => number };
    const next = () => {
      if (gen !== genRef.current) return;
      if (typeof rv.requestVideoFrameCallback === "function") rv.requestVideoFrameCallback(tick);
      else requestAnimationFrame(() => tick(performance.now(), { mediaTime: v.currentTime }));
    };
    const tick = (_now: number, m: { mediaTime: number }) => {
      if (gen !== genRef.current) return;
      if (stopAtRef.current != null && m.mediaTime >= stopAtRef.current) { stopAtRef.current = null; v.pause(); }
      if (!busyRef.current && !v.paused) {
        busyRef.current = true;
        busyP.current = readFrame(gen, Math.round(m.mediaTime * 1000)).catch(() => {}).finally(() => { busyRef.current = false; });
      }
      next();
    };
    next();
  }, [readFrame]);

  /** The user's word edit of one clip's result (“ปรับ”) — the same as the camera screens (lib/useSignEngine.ts adjust). */
  const adjust = useCallback((uid: number | undefined, edit: WordEdit | null) => {
    setResults((prev) => prev.map((x) => (x.uid === uid ? { ...x, edit: edit ?? undefined } : x)));
  }, []);

  const handle = useCallback(async (r: TranslateResult, extra: Partial<VideoResult>) => {
    const vr: VideoResult = { ...r, offset_s: 0, ...extra, title: fileRef.current?.name ?? r.title, uid: ++seqRef.current };
    setResults((prev) => [vr, ...prev].slice(0, 12));
    await say(vr);
  }, [say]);

  /** The clip ended (first play): the last frame finishes, then the utterance request — the early one when it holds exactly these frames. */
  const finish = useCallback(async (gen: number) => {
    await busyP.current;
    if (gen !== genRef.current || !collectRef.current) return;
    collectRef.current = false;
    timeRef.current.ended = performance.now();
    const vv = videoRef.current; if (vv) { vv.playbackRate = 1; setRate(1); }
    const F = framesRef.current;
    setNFrames(F.length);
    if (!F.length || !F.some((f) => f.lh.length || f.rh.length)) {
      dropSpec(); setPhase("done"); setProgress(null);
      setError(F.length ? "ไม่เห็นมือในวิดีโอนี้ — ใช้คลิปที่เห็นมือทั้งสองข้างชัด ๆ" : "อ่านจุด landmark จากวิดีโอไม่ได้เลย");
      return;
    }
    const u = utterance(F, rulesRef.current);
    const frames = cap(u.frames);
    const spec = specRef.current; specRef.current = null;
    const same = !!spec && spec.lastUp === u.lastUp && spec.n === frames.length && spec.tLast === (frames.length ? frames[frames.length - 1].t : 0) && !spec.ctrl.signal.aborted;
    if (spec && !same) { spec.ctrl.abort(); prefetchRef.current = null; }
    setPhase("processing");
    const p0 = 0.6;
    setProgress({ stage: same ? "spotting" : "upload", p: same ? 0.8 : p0 });
    try {
      let r: TranslateResult | undefined;
      if (same) { try { r = await spec!.p; } catch { r = undefined; } }
      if (!r) r = await request(frames, undefined, (x) => setProgress({ stage: x.stage, p: p0 + 0.4 * x.p }));
      if (gen !== genRef.current) return;
      setProgress({ stage: "done", p: 1 });
      const wait = performance.now() - timeRef.current.ended;
      setPhase("done");
      await handle(r, { offset_s: frames[0].t / 1000, wait_ms: Math.round(wait), extract_ms: Math.round(timeRef.current.ended - timeRef.current.start), frames_n: frames.length, early: same });
    } catch (e) { if (gen === genRef.current) { setPhase("error"); setError(`ประมวลผลไม่สำเร็จ: ${friendlyError(e)}`); } }
    finally { setTimeout(() => setProgress(null), 600); }
  }, [request, handle, dropSpec]);

  /** Play the clip from the start and read it (first play = collect + translate). */
  const start = useCallback(async () => {
    const v = videoRef.current, c = canvasRef.current;
    if (!v || !c || !urlRef.current) return;
    unlockAudio();
    const gen = ++genRef.current;
    dropSpec(); setError("");
    setPhase("loading");
    try { await detector(); }
    catch (e) { setPhase("error"); setError(`MediaPipe ใช้งานไม่ได้: ${(e as Error).message}`); return; }
    if (gen !== genRef.current) return;
    const ex = new ExpressionModel(); exprRef.current = ex; await ex.load();          // fresh crop buffer per run (the clip's times restart at 0)
    emoRef.current.reset(); lastEmoRef.current = undefined; nRef.current = 0;
    normRef.current = null;
    framesRef.current = []; setNFrames(0); collectRef.current = true; stopAtRef.current = null;
    warmRef.current = 0;
    v.playbackRate = detMsRef.current ? rateFor(detMsRef.current) : 0.5;      // the first clip starts careful; corrected after its first frames
    setRate(v.playbackRate);
    c.width = v.videoWidth; c.height = v.videoHeight;
    v.pause(); v.currentTime = 0;
    await new Promise<void>((ok) => { if (!v.seeking && v.readyState >= 2) ok(); else v.addEventListener("seeked", () => ok(), { once: true }); });
    if (gen !== genRef.current) return;
    setPhase("extracting"); setProgress({ stage: "browser", p: 0 });
    timeRef.current.start = performance.now();
    runLoop(gen);
    v.onended = () => { if (collectRef.current) finish(gen); };
    try { await v.play(); } catch (e) { setPhase("error"); setError(`เล่นวิดีโอไม่ได้: ${(e as Error).message}`); }
  }, [detector, runLoop, finish, dropSpec]);

  /** A file was chosen: show it, then read it at once. */
  const load = useCallback(async (file: File) => {
    unlockAudio();
    genRef.current++; dropSpec(); collectRef.current = false;
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const u = URL.createObjectURL(file);
    urlRef.current = u; fileRef.current = file;
    setFileName(file.name); setUrl(u); setError(""); setDecodeFailed(false); setPhase("loading"); setProgress(null);
    const v = videoRef.current;
    if (!v) return;
    v.src = u; v.muted = true; v.playsInline = true;
    try {
      await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error("decode")); });
    } catch {
      setDecodeFailed(true); setPhase("error");
      setError("เบราว์เซอร์เปิดไฟล์วิดีโอนี้ไม่ได้ (codec ไม่รองรับ) — ใช้ “ให้เซิร์ฟเวอร์แยกจุด” ด้านล่าง");
      return;
    }
    setSize([v.videoWidth || 16, v.videoHeight || 9]);
    await start();
  }, [start, dropSpec]);

  /** Fallback for a file the browser cannot decode: the server extracts the landmarks (Python MediaPipe; slower). */
  const onServer = useCallback(async () => {
    const file = fileRef.current;
    if (!file) return;
    unlockAudio();
    const gen = ++genRef.current;
    setError(""); setPhase("processing");
    const t0 = performance.now();
    try {
      const r = await translateVideoOnServerStream(file, optsRef.current, setProgress);
      if (gen !== genRef.current) return;
      setProgress({ stage: "done", p: 1 }); setPhase("done");
      await handle(r, { offset_s: 0, wait_ms: Math.round(performance.now() - t0), server: true });
    } catch (e) { setPhase("error"); setError(`ประมวลผลวิดีโอไม่สำเร็จ: ${friendlyError(e)}`); }
    finally { setTimeout(() => setProgress(null), 600); }
  }, [handle]);

  /** Replay (overlay only, nothing re-sent) — the whole clip, or one sign's stretch [from, to] in seconds of the clip. */
  const replay = useCallback(async (from = 0, to?: number) => {
    const v = videoRef.current;
    if (!v || !urlRef.current || collectRef.current) return;
    const gen = ++genRef.current;
    try { await detector(); } catch { /* the video still plays */ }
    v.currentTime = Math.max(0, from);
    v.playbackRate = 1; setRate(1);
    stopAtRef.current = to ?? null;
    runLoop(gen);
    try { await v.play(); } catch { /* user can press play */ }
  }, [detector, runLoop]);

  const clear = useCallback(() => {
    genRef.current++; dropSpec(); collectRef.current = false;
    const v = videoRef.current; if (v) { v.pause(); v.removeAttribute("src"); v.load(); }
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = ""; fileRef.current = null;
    setUrl(""); setFileName(""); setPhase("empty"); setError(""); setDecodeFailed(false); setProgress(null); setSeen(parts(null));
    const c = canvasRef.current; c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
  }, [dropSpec]);

  // a hidden tab gets no video frames: the first play waits (paused) until the page is visible again, so no stretch of the clip is skipped
  useEffect(() => {
    const vis = () => {
      const v = videoRef.current;
      if (!v || !collectRef.current) return;
      if (document.hidden) v.pause(); else v.play().catch(() => {});
    };
    document.addEventListener("visibilitychange", vis);
    return () => document.removeEventListener("visibilitychange", vis);
  }, []);
  useEffect(() => () => { genRef.current++; specRef.current?.ctrl.abort(); if (urlRef.current) URL.revokeObjectURL(urlRef.current); }, []);

  return {
    videoRef, canvasRef, phase, fileName, url, size, fps, nFrames, rate, seen, progress, results, error, setError, decodeFailed, speaking, model, apiDown, vocab, delegate,
    minP: opts.minP ?? DEFAULT_OPTS.minP, load, start, replay, clear, onServer, say, adjust, pronoun,
  };
}
export type VideoEngine = ReturnType<typeof useVideoEngine>;
