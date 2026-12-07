// /speak (อักษรเป็นเสียง): which voice speaks — the local v4 model (default, on this machine) or the OpenAI realtime voice (opt-in).
// Settings live in this browser only. The local call leaves out `nfe` at its default (12), so the default request is exactly the old one.
import type { Voice } from "./api";
import { playBytes, playPcmStream } from "./ttsPlayer";

export type EngineKind = "local" | "openai";
export type SpeakSettings = { engine: EngineKind; nfe: number; oa: Record<Voice, string> };

export const NFE_DEFAULT = 12;
/** the step counts the v4 sampler has EPSS grids for (+ 24 / 32: uniform steps, slower, for comparison) */
export const NFE_STEPS = [6, 7, 10, 12, 16, 24, 32];
export const OA_MODEL = "gpt-realtime-2.1-mini";

export type OaVoice = { id: string; name: string; gender: Voice; feel: string };
export const OA_VOICES: OaVoice[] = [
  { id: "cedar", name: "Cedar", gender: "male", feel: "ทุ้ม อบอุ่น" },
  { id: "alloy", name: "Alloy", gender: "male", feel: "กลาง ๆ ชัดเจน" },
  { id: "ash", name: "Ash", gender: "male", feel: "นุ่ม สบาย ๆ" },
  { id: "echo", name: "Echo", gender: "male", feel: "ก้อง มั่นคง" },
  { id: "verse", name: "Verse", gender: "male", feel: "มีชีวิตชีวา" },
  { id: "marin", name: "Marin", gender: "female", feel: "สดใส เป็นธรรมชาติ" },
  { id: "ballad", name: "Ballad", gender: "female", feel: "อ่อนโยน มีอารมณ์" },
  { id: "coral", name: "Coral", gender: "female", feel: "ร่าเริง อบอุ่น" },
  { id: "sage", name: "Sage", gender: "female", feel: "สุขุม นุ่มนวล" },
  { id: "shimmer", name: "Shimmer", gender: "female", feel: "ใส สว่าง" },
];
export const OA_DEFAULT: Record<Voice, string> = { male: "alloy", female: "marin" };
export const DEMO_TEXT = "เฮ้ สวัสดีวันนี้ดูอารมณ์ดีนะ";
export const voiceName = (id: string) => OA_VOICES.find((v) => v.id === id)?.name ?? id;

const KEY = "thaislm.speak.adv";
export const DEFAULTS: SpeakSettings = { engine: "local", nfe: NFE_DEFAULT, oa: { ...OA_DEFAULT } };
export function loadSettings(): SpeakSettings {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) ?? "null") as Partial<SpeakSettings> | null;
    if (!s) return DEFAULTS;
    const ok = (g: Voice, id?: string) => (OA_VOICES.some((v) => v.id === id && v.gender === g) ? id! : OA_DEFAULT[g]);
    return { engine: s.engine === "openai" ? "openai" : "local", nfe: NFE_STEPS.includes(s.nfe ?? 0) ? s.nfe! : NFE_DEFAULT,
      oa: { male: ok("male", s.oa?.male), female: ok("female", s.oa?.female) } };
  } catch { return DEFAULTS; }
}
export function saveSettings(s: SpeakSettings) { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* storage blocked */ } }

export type Request = { text: string; voice: Voice; emotion: string; intensity: number; engine: EngineKind; nfe: number; oaVoice: string };
/** What a request sounds like — the cache key of its audio (same key = same sound). */
export const soundKey = (r: Request) =>
  r.engine === "openai" ? `oa|${r.oaVoice}|${r.emotion}|${r.intensity}|${r.text}` : `v4|${r.voice}|${r.nfe}|${r.emotion}|${r.intensity}|${r.text}`;

async function fail(r: Response, who: string): Promise<never> {
  let msg = "";
  try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : ""; } catch { /* not json */ }
  if (r.status === 400) throw new Error("ไม่มีคำให้ออกเสียง");
  if (r.status === 503 && who === "OpenAI") throw new Error("ยังไม่ได้ตั้ง OPENAI_API_KEY บนเซิร์ฟเวอร์");
  throw new Error(`${who}: สร้างเสียงไม่สำเร็จ (${r.status})${msg ? ` — ${msg}` : ""}`);
}

/** Speak a request; resolves with the sentence's audio (WAV) when it has finished playing (null = stopped). */
export async function speakNow(q: Request, onStart: () => void, signal?: AbortSignal): Promise<ArrayBuffer | null> {
  const emo = q.emotion === "neutral" ? null : q.emotion;
  if (q.engine === "openai") {
    const r = await fetch("/tts/v1/speak/openai/stream", { method: "POST", headers: { "content-type": "application/json" }, signal,
      body: JSON.stringify({ text: q.text, voice: q.oaVoice, emotion: emo ?? "neutral", intensity: emo ? q.intensity : 0.5 }) });
    if (!r.ok) await fail(r, "OpenAI");
    return playPcmStream(r, Number(r.headers.get("X-Sample-Rate")) || 24000, onStart);
  }
  const body: Record<string, unknown> = { text: q.text, voice: q.voice };
  if (emo) { body.emotion = emo; body.intensity = q.intensity; }
  if (q.nfe !== NFE_DEFAULT) body.nfe = q.nfe;                 // default: the request stays exactly the one every other screen sends
  const r = await fetch("/tts/v1/speak", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
  if (!r.ok) await fail(r, "Local V4");
  const wav = await r.arrayBuffer();
  await playBytes(wav, onStart);
  return wav;
}

/** Is the OpenAI voice configured on the server? (no key → the option is shown as unavailable) */
export async function openaiStatus(): Promise<boolean> {
  try { const r = await fetch("/tts/v1/openai/status"); return r.ok && !!(await r.json()).ok; } catch { return false; }
}

const demoCache = new Map<string, Promise<ArrayBuffer>>();
/** A voice's stored demo (public/voices/openai/<id>.mp3, recorded once with the API) — no API call. */
export function playDemo(id: string, onStart?: () => void) {
  let p = demoCache.get(id);
  if (!p) {
    p = fetch(`/voices/openai/${id}.mp3`).then((r) => { if (!r.ok) throw new Error(`demo ${r.status}`); return r.arrayBuffer(); });
    p.catch(() => demoCache.delete(id));
    demoCache.set(id, p);
  }
  return p.then((b) => playBytes(b, onStart));
}
