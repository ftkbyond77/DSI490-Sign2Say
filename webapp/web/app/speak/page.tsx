"use client";
// อักษรเป็นเสียง (/speak): the signer types, the app speaks it aloud — male or female voice. With the face on (a small camera bubble), the
// expression of the last few seconds gives the voice its emotion; with it off the voice is neutral. Pure use of the existing services:
// TTS = tts /v1/speak (same model, same settings as every other screen), face = sign-api /v1/face. Nothing else on the site changes.
// Advanced settings (opt-in): the local sampler's steps (NFE, default 12 = the request is unchanged) or the OpenAI realtime voice.
import dynamic from "next/dynamic";
import { useCallback, useEffect, useRef, useState } from "react";
import AppShell from "@/components/AppShell";
import { FACE_ICON, FACE_TH, warmVoice, type Voice } from "@/lib/api";
import { playBytes, playbackBands, stopPlayback, unlockPlayer } from "@/lib/ttsPlayer";
import { DEFAULTS, NFE_DEFAULT, loadSettings, openaiStatus, saveSettings, soundKey, speakNow, voiceName, type EngineKind, type Request,
  type SpeakSettings } from "@/lib/speakEngine";
import AdvancedSheet from "@/components/speak/AdvancedSheet";
import VoiceGlyph from "@/components/speak/VoiceGlyph";
import VoicePrint from "@/components/speak/VoicePrint";
import { MOOD_COLORS } from "@/lib/moodColors";
import { NEUTRAL, useFaceMood, type VoiceMood } from "@/lib/useFaceMood";
import { getDetector } from "@/lib/detector";
import type { OrbPhase } from "@/components/speak/VoiceOrb";
import "./speak.css";

const VoiceOrb = dynamic(() => import("@/components/speak/VoiceOrb"), { ssr: false, loading: () => <div className="orb-gl"><div className="orb-css" /></div> });

const MAX = 400;                                   // the tts service's limit per request
type Said = { id: number; text: string; voice: Voice; emotion: string; intensity: number; at: number; engine?: EngineKind; nfe?: number; oaVoice?: string };
const HKEY = "thaislm.speak.history", VKEY = "thaislm.speak.voice";
const load = <T,>(k: string, d: T): T => { try { const s = localStorage.getItem(k); return s ? (JSON.parse(s) as T) : d; } catch { return d; } };
const save = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage blocked */ } };

// polite ending that follows the chosen voice (ครับ for the male voice, ค่ะ / คะ for the female one)
const QUESTION = /(ไหม|มั้ย|หรือ|อะไร|ที่ไหน|เท่าไห?ร?่|ยังไง|อย่างไร|ใคร|เมื่อไห?ร?่|กี่|\?)\s*$/;
const particle = (head: string, v: Voice) => (v === "male" ? "ครับ" : QUESTION.test(head) || /นะ\s*$/.test(head) ? "คะ" : "ค่ะ");
function swapParticle(text: string, v: Voice) {
  const m = text.match(/^([\s\S]*?)(ครับ|ค่ะ|คะ)([\s?!.]*)$/);
  return m ? m[1] + particle(m[1], v) + m[3] : text;
}
const PHRASES = ["สวัสดี", "ขอบคุณ", "ขอโทษ", "{I}หูหนวก ใช้ภาษามือ", "ช่วยเขียนให้อ่านได้ไหม", "รอสักครู่นะ", "ห้องน้ำอยู่ที่ไหน", "ราคาเท่าไหร่", "ไม่เป็นไร"];
const withP = (p: string, v: Voice) => { const s = p.replace("{I}", v === "male" ? "ผม" : "ฉัน"); return s + particle(s, v); };

/** a history row as a request (rows saved before the advanced settings existed = the local voice at its default steps) */
const reqOf = (s: Omit<Said, "id" | "at">): Request => ({ text: s.text, voice: s.voice, emotion: s.emotion, intensity: s.intensity,
  engine: s.engine ?? "local", nfe: s.nfe ?? NFE_DEFAULT, oaVoice: s.oaVoice ?? "" });
const keyOf = (s: Omit<Said, "id" | "at">) => soundKey(reqOf(s));
const engineLabel = (s: Omit<Said, "id" | "at">) => (s.engine === "openai" ? `OpenAI · ${voiceName(s.oaVoice ?? "")}`
  : `${s.voice === "male" ? "ชาย" : "หญิง"}${(s.nfe ?? NFE_DEFAULT) !== NFE_DEFAULT ? ` · NFE ${s.nfe}` : ""}`);
const moodLabel = (e: string) => `${FACE_ICON[e] ?? ""} ${e === "neutral" ? "ปกติ" : FACE_TH[e] ?? e}`;

export default function SpeakPage() {
  const [text, setText] = useState("");
  const [voice, setVoice] = useState<Voice>("male");
  const [faceOn, setFaceOn] = useState(false);
  const [phase, setPhase] = useState<OrbPhase>("idle");
  const [playing, setPlaying] = useState<number | null>(null);      // the history row being played (null = the composer / nothing)
  const [error, setError] = useState("");
  const [ready, setReady] = useState<"ready" | "starting" | "down">("starting");
  const [said, setSaid] = useState<Said[]>([]);
  const [used, setUsed] = useState<VoiceMood | null>(null);        // the mood the last sentence was spoken with
  const [cfg, setCfg] = useState<SpeakSettings>(DEFAULTS);
  const [adv, setAdv] = useState(false);
  const [oaOk, setOaOk] = useState<boolean | null>(null);
  // OpenAI chosen but the server has no key → speak with the local voice (said in the badge) instead of failing every sentence
  const engine: EngineKind = cfg.engine === "openai" && oaOk !== false ? "openai" : "local";
  const face = useFaceMood(faceOn);
  const audio = useRef(new Map<string, ArrayBuffer>());
  const seq = useRef(0);
  const box = useRef<HTMLTextAreaElement>(null);
  const warmAt = useRef(0);

  useEffect(() => {
    setVoice(load<Voice>(VKEY, "male") === "female" ? "female" : "male");
    setSaid(load<Said[]>(HKEY, []).slice(0, 12));
    setCfg(loadSettings());
    void openaiStatus().then(setOaOk);
    // is the voice up? (docker compose opens the site before the tts container is ready) — ask again until it answers
    let stop = false, timer = 0;
    const probe = () => fetch("/tts/v1/health").then((r) => {
      if (stop) return;
      if (r.ok) { setReady("ready"); return; }
      setReady(r.status === 503 ? "starting" : "down"); timer = window.setTimeout(probe, 4000);
    }).catch(() => { if (!stop) { setReady("down"); timer = window.setTimeout(probe, 4000); } });
    probe();
    return () => { stop = true; window.clearTimeout(timer); stopPlayback(); };
  }, []);

  const chooseVoice = (v: Voice) => {
    setVoice(v); save(VKEY, v);
    setText((t) => swapParticle(t, v));
  };

  const run = useCallback(async (item: Omit<Said, "id" | "at">, row: number | null) => {
    unlockPlayer();                                       // inside the click / key press: playback is allowed later
    setError(""); setPlaying(row); setPhase("busy");
    try {
      const k = keyOf(item), have = audio.current.get(k);
      if (have) { await playBytes(have, () => setPhase("speaking")); return true; }
      const wav = await speakNow(reqOf(item), () => setPhase("speaking"));
      if (item.engine !== "openai") setReady("ready");
      if (!wav) return false;                               // stopped while it was still arriving
      audio.current.set(k, wav);
      if (audio.current.size > 24) audio.current.delete(audio.current.keys().next().value as string);
      return true;
    } catch (e) {
      setError((e as Error).message || "สร้างเสียงไม่สำเร็จ");
      return false;
    } finally { setPhase("idle"); setPlaying(null); }
  }, []);

  const say = useCallback(async () => {
    const t = text.trim();
    if (!t || phase !== "idle") return;
    const m = faceOn ? face.snapshot() : NEUTRAL;
    setUsed(m);
    const item = { text: t, voice, emotion: m.emotion, intensity: m.intensity, engine,
      ...(engine === "openai" ? { oaVoice: cfg.oa[voice] } : { nfe: cfg.nfe }) };
    if (await run(item, null)) {
      setText((cur) => (cur.trim() === t ? "" : cur));          // ready for the next sentence; the history keeps it (✎ brings it back)
      setSaid((h) => {
        const next = [{ ...item, id: Date.now() + seq.current++, at: Date.now() }, ...h.filter((x) => keyOf(x) !== keyOf(item))].slice(0, 12);
        save(HKEY, next);
        return next;
      });
    }
  }, [cfg, engine, face, faceOn, phase, run, text, voice]);
  const setSettings = (s: SpeakSettings) => { setCfg(s); saveSettings(s); };
  const closeAdv = useCallback(() => setAdv(false), []);

  const stop = () => { stopPlayback(); setPhase("idle"); setPlaying(null); };
  const onKey = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void say(); }
    else if (e.key === "Escape" && phase !== "idle") stop();
  };
  const onFocus = () => { if (engine === "local" && Date.now() - warmAt.current > 20000) { warmAt.current = Date.now(); warmVoice(); } };
  const insert = (p: string) => {
    const s = withP(p, voice);
    setText((t) => (t.trim() ? `${t.trimEnd()} ${s}` : s).slice(0, MAX));
    box.current?.focus();
  };
  // the face detector (MediaPipe, ~14 MB) is fetched only when the face switch is about to be used — not for people who just type
  const preloadFace = () => { getDetector().catch(() => { /* reported when the camera opens */ }); };
  const download = (s: Said) => {
    const b = audio.current.get(keyOf(s));
    if (!b) return;
    const url = URL.createObjectURL(new Blob([b], { type: "audio/wav" }));
    const a = document.createElement("a");
    a.href = url; a.download = `sign2say-${new Date(s.at).toISOString().slice(0, 19).replace(/[:T]/g, "-")}.wav`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };
  const forget = (id: number) => setSaid((h) => { const n = h.filter((x) => x.id !== id); save(HKEY, n); return n; });

  const faceLive = faceOn && face.status === "on";
  const live = faceLive ? face.mood : NEUTRAL;
  const orbMood = phase !== "idle" && used ? used.emotion : live.emotion;
  const busy = phase !== "idle";
  const faceMsg = face.status === "starting" ? "กำลังเปิดกล้อง…" : face.status === "denied" ? "ไม่ได้รับอนุญาตให้ใช้กล้อง"
    : face.status === "error" ? "เปิดกล้องไม่ได้" : face.status === "on" && !face.seen ? "ให้กล้องเห็นหน้าและไหล่" : "";

  return (
    <AppShell>
      <div className="title-row spk-title rise">
        <div><div className="hello">พิมพ์แล้วให้เครื่องพูดแทนคุณ</div><h1>อักษรเป็นเสียง</h1></div>
        {cfg.engine === "openai" && oaOk === false
          ? <span className="spk-ready down" role="status">OpenAI ยังไม่ได้ตั้งค่า · ใช้ Local แทน</span>
          : engine === "openai"
          ? <span className={`spk-ready ${oaOk ? "ready" : "starting"}`} role="status">{oaOk ? "OpenAI พร้อม" : "กำลังตรวจ OpenAI…"}</span>
          : <span className={`spk-ready ${ready}`} role="status">{ready === "ready" ? "เสียงพร้อม" : ready === "starting" ? "กำลังเตรียมเสียง…" : "เชื่อมต่อเสียงไม่ได้"}</span>}
      </div>

      <div className="spk-grid">
        {/* the voice: orb + face bubble + how it sounds */}
        <section className={`spk-stage rise d1 is-${phase}`} aria-label="เสียงพูด"
          style={{ "--spk-a": (MOOD_COLORS[orbMood] ?? MOOD_COLORS.neutral)[0], "--spk-b": (MOOD_COLORS[orbMood] ?? MOOD_COLORS.neutral)[1] } as React.CSSProperties}>
          <VoicePrint phase={phase} mood={orbMood} />
          <div className={`orb-wrap ${phase}`}>
            <button className="orb-btn" onClick={busy ? stop : () => void say()} disabled={!busy && !text.trim()}
              aria-label={busy ? "หยุดพูด" : "พูดข้อความ"} title={busy ? "หยุด (Esc)" : "พูด (Enter)"}>
              <VoiceOrb phase={phase} mood={orbMood} bands={playbackBands} />
            </button>

            <div className={`pebble ${faceOn ? "on" : ""} ${face.status === "on" && face.seen ? "seen" : ""} mood-${live.emotion}`}>
              <video ref={face.videoRef} muted playsInline aria-hidden />
              {faceOn ? <span className="pebble-badge" aria-hidden>{FACE_ICON[live.emotion] ?? "😐"}</span>
                : <svg className="pebble-off" viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden>
                  <path d="M3 3l18 18M15 7h1.2a2 2 0 0 1 2 2v.3L21 7.5v9M9.5 5H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h11a2 2 0 0 0 1.6-.8" /></svg>}
            </div>
          </div>

          <p className="stage-line" aria-live="polite">
            {phase === "busy" ? "กำลังสร้างเสียง…" : phase === "speaking" ? `กำลังพูด · ${moodLabel(used?.emotion ?? "neutral")}`
              : faceLive ? <>เสียงจะออกมาแบบ <b>{moodLabel(live.emotion)}</b></> : <>เสียงปกติ{!faceOn && <span className="muted"> · เปิดสีหน้าเพื่อใส่อารมณ์</span>}</>}
          </p>

          <button className="adv-open" onClick={() => setAdv(true)} aria-haspopup="dialog" title="ตั้งค่าเสียงขั้นสูง" aria-label="ตั้งค่าเสียงขั้นสูง">
            {engine === "openai" ? <VoiceGlyph id={cfg.oa[voice]} size={26} />
              : <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
                <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>}
            <span>{engine === "openai" ? `OpenAI · ${voiceName(cfg.oa[voice])}` : `Local V4 · NFE ${cfg.nfe}`}</span>
          </button>

          <div className="stage-ctrl">
            <div className="voice-seg" role="radiogroup" aria-label="เสียง" data-v={voice}>
              {(["male", "female"] as const).map((v) => (
                <button key={v} role="radio" aria-checked={voice === v} className={voice === v ? "on" : ""} onClick={() => chooseVoice(v)} disabled={busy}>
                  {/* the voice's pitch as a wave: long, low swells for the male voice, quicker higher ones for the female voice */}
                  <svg className="seg-wave" viewBox="0 0 48 16" aria-hidden><path d={v === "male"
                    ? "M-24 8q6-6 12 0t12 0 12 0 12 0 12 0 12 0 12 0" : "M-24 8q3-6 6 0t6 0 6 0 6 0 6 0 6 0 6 0 6 0 6 0 6 0 6 0 6 0 6 0 6 0"} /></svg>
                  <span className="seg-txt">{v === "male" ? "เสียงชาย" : "เสียงหญิง"}
                    {engine === "openai" && <small>{voiceName(cfg.oa[v])}</small>}</span>
                </button>
              ))}
            </div>
            <label className={`face-switch ${faceOn ? "on" : ""}`} onPointerEnter={preloadFace} onFocus={preloadFace}>
              <input type="checkbox" role="switch" checked={faceOn} onChange={(e) => setFaceOn(e.target.checked)} />
              <span className="track" aria-hidden><i /></span>
              <span>ใช้สีหน้า{faceMsg && <small>{faceMsg}</small>}</span>
            </label>
          </div>
        </section>

        {/* what to say */}
        <section className="spk-compose rise d2" aria-label="ข้อความ">
          <div className="compose-box">
            <textarea ref={box} value={text} maxLength={MAX} rows={4} placeholder="พิมพ์สิ่งที่อยากพูด…" aria-label="ข้อความที่จะพูด"
              onChange={(e) => setText(e.target.value)} onKeyDown={onKey} onFocus={onFocus} />
            {text && <button className="clear" onClick={() => { setText(""); box.current?.focus(); }} aria-label="ล้างข้อความ" title="ล้างข้อความ">×</button>}
          </div>
          <div className="phrases" aria-label="ประโยคที่ใช้บ่อย">
            {PHRASES.map((p) => <button key={p} onClick={() => insert(p)}>{withP(p, voice)}</button>)}
          </div>
          <div className="compose-foot">
            <small className={`count ${text.length > MAX - 40 ? "near" : ""}`}>{text.length}/{MAX}<span className="kbd-hint"> · Enter พูด · Shift+Enter ขึ้นบรรทัด</span></small>
            {busy && playing === null
              ? <button className="btn spk-go is-stop" onClick={stop}><span className="spk-sq" aria-hidden />หยุด</button>
              : <button className="btn spk-go" onClick={() => void say()} disabled={!text.trim() || busy}>
                  <img src="/ui/nav-speak.svg" width={22} height={22} alt="" aria-hidden />พูด</button>}
          </div>
          {error && <p className="spk-error" role="alert">{error}{engine === "local" && ready !== "ready" && " — ระบบเสียงอาจยังเริ่มไม่เสร็จ ลองอีกครั้งในไม่กี่วินาที"}</p>}
        </section>

        {/* spoken before: tap to say it again */}
        <section className="spk-history rise d3" aria-label="พูดไปแล้ว">
          <h2>พูดไปแล้ว</h2>
          {said.length === 0 ? <p className="empty">ประโยคที่พูดแล้วจะอยู่ตรงนี้ แตะเพื่อพูดซ้ำได้ทันที</p> : (
            <ul>
              {said.map((s) => (
                <li key={s.id} className={playing === s.id ? "playing" : ""}>
                  <button className="say-again" onClick={() => (playing === s.id ? stop() : void run(s, s.id))} disabled={busy && playing !== s.id}
                    aria-label={playing === s.id ? "หยุด" : `พูดซ้ำ: ${s.text}`}>
                    <span className="t">{s.text}</span>
                    <span className="meta">{engineLabel(s)} · {moodLabel(s.emotion)}</span>
                  </button>
                  <div className="row-act">
                    <button onClick={() => { setText(s.text); box.current?.focus(); }} aria-label="แก้ข้อความนี้" title="แก้ข้อความนี้">
                      <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M4 20h4L19 9l-4-4L4 16v4zM13.5 6.5l4 4" /></svg>
                    </button>
                    {audio.current.has(keyOf(s)) && (
                      <button onClick={() => download(s)} aria-label="บันทึกไฟล์เสียง" title="บันทึกไฟล์เสียง (.wav)">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14" /></svg>
                      </button>)}
                    <button onClick={() => forget(s.id)} aria-label="ลบออกจากรายการ" title="ลบออกจากรายการ">×</button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
      <AdvancedSheet open={adv} onClose={closeAdv} s={cfg} set={setSettings} gender={voice} setGender={chooseVoice} oaOk={oaOk} busy={busy} />
    </AppShell>
  );
}
