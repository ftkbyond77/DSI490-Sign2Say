import type { LmFrame } from "./holistic";
import type { FaceCrop } from "./expression";
import { userBank } from "./mysigns";
import { httpMessage } from "./errors";

/** The face branch's answer (modules/face_fer.py): the expression read from the face PICTURE, kept apart from the sign result (late fusion). */
export type FerSummary = { expression: string; confidence: number; valid_frac: number; quality: number; stable: number; n: number; probs: Record<string, number> | null };
export type FaceFer = { ok: boolean; model?: string; n_frames?: number; latency_ms?: number; summary: FerSummary; per_segment: FerSummary[]; sign_modified: false;
  track?: { t: number; expression: string; confidence: number; valid: boolean }[]; error?: string };

export const FACE_TH: Record<string, string> = { neutral: "เป็นกลาง", happy: "มีความสุข", sad: "เศร้า", angry: "โกรธ", surprise: "ประหลาดใจ", fear: "กลัว", disgust: "รังเกียจ", unknown: "ไม่แน่ใจ" };
export const FACE_CLASS: Record<string, string> = { neutral: "Neutral", happy: "Happy", sad: "Sad", angry: "Angry", surprise: "Surprise", fear: "Fear", disgust: "Disgust", unknown: "Unknown" };
export const FACE_ICON: Record<string, string> = { neutral: "😐", happy: "😊", sad: "😢", angry: "😠", surprise: "😮", fear: "😨", disgust: "😖", unknown: "❔" };

/** One short line for the face branch's reading of a result ("สีหน้า (จากภาพ): Surprise · ประหลาดใจ 62%"), or "" when the branch gave nothing. Display only. */
export function ferCue(f?: FaceFer): string {
  if (!f?.ok) return "";
  const s = f.summary;
  return s.expression === "unknown" ? "สีหน้า (จากภาพ): Unknown · ไม่แน่ใจ" : `สีหน้า (จากภาพ): ${FACE_CLASS[s.expression] ?? s.expression} · ${FACE_TH[s.expression] ?? s.expression} ${Math.round(s.confidence * 100)}%`;
}

/** The face class of a result, for the card: the face model's summary (face_fer) when it answered, else the sign pipeline's face cue
 *  (blendshapes, r.face.emotion). `near` = the most likely class when the model said "unknown" (shown as a hint, never as the answer).
 *  `perWord[i]` = the face model's class during the i-th sign (segments without transitions), when it has one. Display only. */
export type FaceClassInfo = { cls: string; conf: number | null; source: "model" | "cue"; near?: { cls: string; p: number }; perWord: (FerSummary | null)[] };
export function faceClass(r: TranslateResult): FaceClassInfo | null {
  const f = r.face_fer;
  const signsIdx = r.segments.map((s, i) => (s.status !== "transition" ? i : -1)).filter((i) => i >= 0);
  if (f?.ok) {
    const s = f.summary;
    let near: FaceClassInfo["near"];
    if (s.expression === "unknown" && s.probs) {
      const top = Object.entries(s.probs).sort((a, b) => b[1] - a[1])[0];
      if (top) near = { cls: top[0], p: top[1] };
    }
    const per = f.per_segment?.length === r.segments.length ? signsIdx.map((i) => f.per_segment[i] ?? null) : [];
    return { cls: s.expression, conf: s.expression === "unknown" ? null : s.confidence, source: "model", near, perWord: per };
  }
  const e = r.face?.affect?.emotion ?? r.face?.emotion;
  if (e) return { cls: e, conf: r.face?.affect?.confidence ?? null, source: "cue", perWord: [] };
  return null;
}

export type Segment = { t0: number; t1: number; status: "accepted" | "uncertain" | "unknown" | "transition"; word: string; p: number; candidates: string[];
  candidate_scores?: { word: string; score?: number | null }[]; emb?: string; kind?: "sign" | "letter"; hand_frac?: number };
export type TranslateResult = {
  uid?: number;                 // client-side identity of one result card (never from the server)
  edit?: import("./sentence").WordEdit;   // client-side: the user's word edit applied with “ปรับคำ” (never from the server)
  title?: string;
  duration_s: number;
  sentence: string;
  segments: Segment[];
  language: { sentence_th?: string; tentative_sentence_th?: string; meaning_th?: string; evidence_gloss?: string; evidence_guard?: string; provider?: string };
  face: { question_yesno?: boolean; question_furrow?: boolean; question_wh?: boolean; negation?: boolean; affirmation?: boolean; emotion?: string;
    emotion_th?: string; intensity?: number; brow_furrow_rel?: number | null;
    affect?: { emotion?: string; intensity?: number; confidence?: number } };
  face_fer?: FaceFer;
  timings_ms: Record<string, number>;
  vocab: string;
  model: string;
  mirrored_to_right_hand?: boolean;
  audio_wav_b64?: string | null;
  spoken?: "sentence" | "tentative";
  speak_text?: string;            // the server returned without audio (TTS_DEFER): the web fetches it with speak()
  speak_emotion?: string | null;
  speak_intensity?: number | null;
  speculative?: boolean;
};
/** speak: "off" = silent; anything else speaks what the screen shows, by the word filter (minP): 0 → every word, 0.5 / 0.8 → only the
 *  words at or above it (accepted ones always), a pause where a sign is below it. ("confident" and "all" are the same since v11 — kept
 *  so that saved settings still load.) */
export type Speak = "off" | "confident" | "all";
/** The voice of the speech: male (default) or female — speech v3 voice profiles. */
export type Voice = "male" | "female";
export type Alphabet = "en" | "th" | "both" | "off";
/** Display filter for words the server did not accept: 0 = no threshold (every word shown), else shown when P(correct) ≥ it,
 *  otherwise [?]. Accepted words are always shown. Sent to the server with the voice so that the speech follows it. */
export type MinP = 0 | 0.5 | 0.8;
export type Options = { vocab: "conversation" | "full"; llm: boolean; speak: Speak; faceQuestion: boolean; alphabet: Alphabet; minP: MinP; voice: Voice };
export type Progress = { stage: string; p: number };
type OnProgress = (x: Progress) => void;

async function check(r: Response) {
  if (!r.ok) throw new Error(httpMessage(r.status, await r.text()));
  return r.json();
}

export async function translateFrames(frames: LmFrame[], width: number, height: number, o: Options): Promise<TranslateResult> {
  const t0 = frames.length ? frames[0].t : 0;
  const body = { frames: frames.map((f) => ({ ...f, t: f.t - t0 })), width, height, vocab: o.vocab, llm: o.llm, speak: o.speak !== "off",
    speak_min_p: o.minP ?? 0.8, voice: o.voice ?? "male" };
  return check(await fetch("/api/v1/translate", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }));
}

/** Read an NDJSON progress stream: {"stage","p"} lines, then {"result"} (or {"error"}). */
async function readStream(r: Response, onProgress: OnProgress): Promise<TranslateResult> {
  if (!r.ok || !r.body) throw new Error(httpMessage(r.status, await r.text()));
  const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
      if (!line) continue;
      const m = JSON.parse(line);
      if (m.result) return m.result as TranslateResult;
      if (m.error) throw new Error(m.error);
      if (m.stage) onProgress({ stage: m.stage, p: m.p });
    }
    if (done) throw new Error("การเชื่อมต่อหลุดก่อนได้ผลลัพธ์");
  }
}

type CapturePerf = { mode: "default" | "nofx"; fps?: number; face_every?: number };

/** The body of /v1/translate(/stream) — one builder, so a request sent early can be checked against the one the screen would send now. */
export function translateBody(frames: LmFrame[], width: number, height: number, o: Options, faceBaseline?: number[] | null, capturePerf?: CapturePerf,
  faceCrops?: FaceCrop[]) {
  const t0 = frames.length ? frames[0].t : 0;
  return { frames: frames.map((f) => ({ ...f, t: f.t - t0 })), width, height, vocab: o.vocab, llm: o.llm, speak: o.speak !== "off",
    speak_min_p: o.minP ?? 0.8, voice: o.voice ?? "male", face_question: o.faceQuestion, face_baseline: faceBaseline ?? null, user_bank: userBank(), alphabet: o.alphabet,
    ...(faceCrops?.length ? { face_crops: faceCrops } : {}),
    ...(capturePerf ? { perf_mode: capturePerf.mode, client_fps: capturePerf.fps, face_every: capturePerf.face_every } : {}) };
}

export async function translateFramesStream(frames: LmFrame[], width: number, height: number, o: Options, onProgress: OnProgress,
  faceBaseline?: number[] | null, signal?: AbortSignal, capturePerf?: CapturePerf,
  faceCrops?: FaceCrop[]): Promise<TranslateResult> {
  const body = translateBody(frames, width, height, o, faceBaseline, capturePerf, faceCrops);
  onProgress({ stage: "upload", p: 0.01 });
  return readStream(await fetch("/api/v1/translate/stream", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal }), onProgress);
}

export async function translateVideoOnServerStream(file: File, o: Options, onProgress: OnProgress): Promise<TranslateResult> {
  const fd = new FormData();
  fd.append("file", file);
  const q = new URLSearchParams({ vocab: o.vocab, llm: String(o.llm), speak: String(o.speak !== "off"), speak_min_p: String(o.minP ?? 0.8), voice: o.voice ?? "male",
    face_question: String(o.faceQuestion), alphabet: o.alphabet });
  onProgress({ stage: "upload", p: 0.01 });
  return readStream(await fetch(`/api/v1/translate/video/stream?${q}`, { method: "POST", body: fd }), onProgress);
}

export async function translateVideoOnServer(file: File, o: Options): Promise<TranslateResult> {
  const fd = new FormData();
  fd.append("file", file);
  const q = new URLSearchParams({ vocab: o.vocab, llm: String(o.llm), speak: String(o.speak !== "off"), speak_min_p: String(o.minP ?? 0.8), voice: o.voice ?? "male" });
  return check(await fetch(`/api/v1/translate/video?${q}`, { method: "POST", body: fd }));
}

/** v10 streaming recognition: a word read while the person is still signing — confirmed (final) or partial (may change). */
export type LiveWord = { word: string; status: Segment["status"]; p?: number; latency?: number };
export type LiveWords = { confirmed: LiveWord[]; partial: LiveWord[]; final: boolean };

/** One WebSocket per live utterance (/api/v1/live): frames go up as the camera sees them, words come back while signing.
 *  Frames added before the socket is open are queued; `end()` asks for the rest (hands down); `close()` drops the stream. */
export function openLive(width: number, height: number, o: Options, onWords: (w: LiveWords) => void) {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/v1/live`);
  const queue: string[] = [];
  const words: LiveWords = { confirmed: [], partial: [], final: false };
  let t0: number | null = null, done = false;
  const post = (m: string) => {
    if (ws.readyState === WebSocket.OPEN) ws.send(m);
    else if (ws.readyState === WebSocket.CONNECTING) queue.push(m);
  };
  ws.onopen = () => {
    ws.send(JSON.stringify({ hw: [height, width], vocab: o.vocab, alphabet: o.alphabet }));
    queue.forEach((m) => ws.send(m)); queue.length = 0;
  };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    words.confirmed = [...words.confirmed, ...(m.confirmed ?? [])]; words.partial = m.partial ?? []; words.final = !!m.final;
    onWords({ ...words });
  };
  return {
    add(f: LmFrame) { if (done) return; if (t0 === null) t0 = f.t; post(JSON.stringify({ ...f, t: f.t - t0 })); },
    end() { if (!done) { done = true; post(JSON.stringify({ end: true })); } },
    // phase 3: the whole-utterance request went out early (hands down) — the stream stops computing (frames are still buffered) so the two do not
    // fight for the CPU; resume() if the hands come back up. Measured: the early request 2.7 → ~1.6 s server time without the overlapping stream step.
    pause() { if (!done) post(JSON.stringify({ pause: true })); },
    resume() { if (!done) post(JSON.stringify({ pause: false })); },
    close() { done = true; try { ws.close(); } catch { /* already closed */ } },
  };
}
export type LiveSocket = ReturnType<typeof openLive>;

export async function info() {
  return check(await fetch("/api/v1/info"));
}

/** Words a user can teach (personal sign memory): the conversation vocabulary + the English letters. */
export async function vocabList(): Promise<string[]> {
  const v = await check(await fetch("/api/v1/vocab"));
  return [...(v.concepts as string[]), ...Array.from({ length: 26 }, (_, i) => String.fromCharCode(65 + i))];
}

/** Phase 4: wake the voice's GPU (laptop clocks drop when idle) right before a sentence is coming; fire-and-forget, never throws. */
export function warmVoice(): void {
  try { fetch("/tts/v1/warm", { method: "POST", keepalive: true }).catch(() => {}); } catch { /* old server / offline */ }
}

/** Speak a text (a "[?]" or "…" in it = a pause / soft hum). Throws a readable message when the voice cannot answer. */
export async function speak(text: string, voice: Voice = "male", emotion?: string | null, intensity?: number | null): Promise<ArrayBuffer> {
  const body: Record<string, unknown> = { text, voice };
  if (emotion) { body.emotion = emotion; body.intensity = intensity ?? 0.5; }          // the face model's emotion, voiced subtly (the server maps/limits it)
  const r = await fetch("/tts/v1/speak", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(r.status === 400 ? "ไม่มีคำให้ออกเสียง" : `เสียงพูดไม่พร้อม (${r.status})`);
  return r.arrayBuffer();
}
