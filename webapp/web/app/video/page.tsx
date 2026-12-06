"use client";
// แปลวิดีโอ — a video file instead of the camera. Left: the clip (tap to choose / drop a file); it plays at once with the landmark overlay while
// the extractor reads it. Right: the words, the spoken sentence and the face class of the latest clip, each sign's stretch of the clip (tap to
// replay it), and the earlier clips. Engine: lib/useVideoEngine.ts.
import { useEffect, useRef, useState } from "react";
import AppShell, { greeting } from "@/components/AppShell";
import SettingsSheet, { QuickOptions } from "@/components/SettingsSheet";
import { Dot, Seen, type Tone } from "@/components/sign/CameraView";
import FaceClass from "@/components/sign/FaceClass";
import Words, { cues, useSigns } from "@/components/sign/Words";
import { AdjustButtons, cardText, SentenceAdjusted, useWordEdit } from "@/components/sign/Adjust";
import { sayable } from "@/lib/shown";
import { Ic, ProgressBar, Sentence } from "@/components/ui";
import { useSignSettings } from "@/lib/useSignEngine";
import { useVideoEngine, type VideoEngine, type VideoResult } from "@/lib/useVideoEngine";

function statusOf(v: VideoEngine): { text: string; tone: Tone } {
  switch (v.phase) {
    case "loading": return { text: "กำลังเตรียมวิดีโอ…", tone: "busy" };
    case "extracting": return { text: `กำลังแยกจุด landmark · ${v.nFrames} เฟรม${v.rate < 0.95 ? ` · เล่นช้า ×${v.rate.toFixed(2)} เพื่ออ่านครบทุกเฟรม` : v.rate > 1.05 ? ` · เร่ง ×${v.rate.toFixed(2)}` : ""}`, tone: "live" };
    case "processing": return { text: "กำลังแปล…", tone: "busy" };
    case "done": return { text: "แปลเสร็จ · กดเล่นเพื่อดูซ้ำ", tone: "ready" };
    case "error": return { text: "มีปัญหา", tone: "off" };
    default: return { text: "ยังไม่มีวิดีโอ", tone: "off" };
  }
}

export default function VideoPage() {
  const settings = useSignSettings();
  const v = useVideoEngine(settings);
  const [hello, setHello] = useState("สวัสดี");
  const [showSettings, setShowSettings] = useState(false);
  const [drag, setDrag] = useState(false);
  const pick = useRef<HTMLInputElement>(null);
  useEffect(() => setHello(greeting()), []);
  const st = statusOf(v);
  const [latest, ...older] = v.results;
  const busy = v.phase === "loading" || v.phase === "extracting" || v.phase === "processing";
  const choose = () => { if (!busy) pick.current?.click(); };
  const onDrop = (ev: React.DragEvent) => {
    ev.preventDefault(); setDrag(false);
    const f = [...ev.dataTransfer.files].find((x) => x.type.startsWith("video/") || /\.(mp4|mov|webm|m4v|mkv|avi)$/i.test(x.name));
    if (f && !busy) v.load(f);
  };

  return (
    <AppShell>
      <div className="title-row rise">
        <div><div className="hello">{hello}</div><h1>แปลวิดีโอ</h1></div>
        <div className="options">
          <QuickOptions s={settings} model={v.model} />
          <button className="icon-btn" onClick={() => setShowSettings(true)} aria-label="ตั้งค่า" title="ตั้งค่า"><Ic n="sliders-teal" /></button>
        </div>
      </div>

      <div className="workspace">
        <section className="cam-col rise d1">
          <input ref={pick} type="file" accept="video/*" hidden onChange={(ev) => { const f = ev.target.files?.[0]; if (f) v.load(f); ev.target.value = ""; }} />
          <div className={`camera vstage ${v.url ? "has" : "empty"} ${drag ? "drag" : ""} ${v.phase === "extracting" ? "signing" : ""}`}
            style={v.url ? { aspectRatio: `${v.size[0]} / ${v.size[1]}` } : undefined}
            onDragOver={(ev) => { ev.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}>
            {/* always in the page: the engine plays the file into it */}
            <video ref={v.videoRef} playsInline muted controls={v.phase === "done" || v.phase === "error"} style={{ visibility: v.url ? "visible" : "hidden" }} />
            <canvas ref={v.canvasRef} style={{ visibility: v.url ? "visible" : "hidden" }} />
            {!v.url && (
              <button className="v-drop" onClick={choose} aria-label="เลือกวิดีโอ">
                <span className="v-drop-ic" aria-hidden>
                  <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 16V4M7 9l5-5 5 5" /><path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" /></svg>
                </span>
                <b>แตะเพื่อเลือกวิดีโอ</b>
                <span>หรือลากไฟล์มาวางที่นี่ · mp4 / mov / webm</span>
                <ol className="cam-checks"><li><span>1</span>หนึ่งประโยคต่อคลิป</li><li><span>2</span>เห็นตัวถึงเอว มือทั้งสองข้างอยู่ในกรอบ</li><li><span>3</span>วิดีโอเล่นเอง ระบบแยกจุดระหว่างเล่น แล้วแปล + อ่านออกเสียง</li></ol>
              </button>
            )}
            {v.url && <div className="tl"><span className="pill"><Dot tone={st.tone} />{st.text}</span></div>}
            {v.url && v.phase !== "done" && v.phase !== "error" && <div className="bl"><Seen e={v} /></div>}
          </div>
          <ProgressBar progress={v.progress} />
          <div className="actions">
            <button className="btn" onClick={choose} disabled={busy}>{v.url ? "เลือกวิดีโอใหม่" : "เลือกวิดีโอ"}</button>
            {v.url && !v.decodeFailed && <button className="btn secondary" onClick={() => v.start()} disabled={busy}>แปลอีกครั้ง</button>}
            {v.url && v.phase === "done" && <button className="btn secondary" onClick={() => v.replay(0)}><Ic n="replay-teal" />เล่นซ้ำ</button>}
          </div>
          {v.decodeFailed && (
            <div className="v-fallback">
              <p className="note">เบราว์เซอร์เปิดไฟล์นี้ไม่ได้ — ให้เซิร์ฟเวอร์แยกจุดแทน (ช้ากว่า แต่รองรับ codec มากกว่า)</p>
              <button className="btn secondary" onClick={v.onServer} disabled={v.phase === "processing"}>ให้เซิร์ฟเวอร์แยกจุด</button>
            </div>
          )}
          {v.error && !v.decodeFailed && <p className="err">{v.error}</p>}
          {v.error && v.decodeFailed && v.phase !== "error" && <p className="err">{v.error}</p>}
          {v.apiDown && <p className="err">กำลังเชื่อมต่อเซิร์ฟเวอร์แปลภาษามือ… (ระบบอาจเพิ่งเริ่มทำงาน — ลองใหม่ให้เองทุกไม่กี่วินาที)</p>}
          <div className="cam-meta">
            <span>{v.fileName ? `${v.fileName}${v.delegate ? ` · ${v.delegate}` : ""}${v.fps ? ` · ${v.fps} fps` : ""}` : "วิดีโอประมวลผลในเบราว์เซอร์ ส่งเฉพาะจุด landmark"}</span>
          </div>
        </section>

        <section className="results" aria-live="polite">
          {latest ? <Latest key={latest.uid} r={latest} v={v} /> : (
            <div className="latest empty rise d2">
              <span className="cap">ผลการแปลวิดีโอ</span>
              <p>{v.phase === "extracting" ? "กำลังอ่านท่าจากวิดีโอ — ผลจะขึ้นเมื่อคลิปจบ" : v.phase === "processing" ? "กำลังแปล…" : "เลือกวิดีโอทางซ้าย — คำที่อ่านได้ เสียงพูด และสีหน้า (Face model) จะแสดงที่นี่"}</p>
            </div>
          )}
          {older.length > 0 && (
            <details className="more-results" open={older.length <= 2}>
              <summary>คลิปก่อนหน้า {older.length} คลิป</summary>
              {older.map((r) => <Previous key={r.uid} r={r} v={v} />)}
            </details>
          )}
        </section>
      </div>
      <datalist id="vocab-list">{v.vocab.map((w) => <option key={w} value={w} />)}</datalist>
      {showSettings && <SettingsSheet s={settings} model={v.model} quick live={false} onClose={() => setShowSettings(false)} />}
    </AppShell>
  );
}

function Latest({ r, v }: { r: VideoResult; v: VideoEngine }) {
  const { words: text, sentence, tentative, edited } = cardText(r, v.minP, v.pronoun);
  const signs = useSigns(r);
  const w = useWordEdit(r, v.adjust);
  const c = cues(r, false);
  const speaking = !!v.speaking;
  const say = sayable(sentence);
  return (
    <article className="latest">
      <span className="cap">ผลล่าสุด{r.title ? ` · ${r.title}` : ""}{edited ? " · แก้ไขแล้ว" : tentative && text ? " · ยังไม่มั่นใจ" : ""}</span>
      <p className={`sentence ${tentative || !text ? "tentative" : ""}`}>
        {text ? <Sentence text={text} /> : signs.length ? (edited ? "ลบคำออกหมดแล้ว — กด “ย้อนกลับ” แล้ว “ปรับคำ” เพื่อนำคำกลับมา" : `เห็น ${signs.length} ท่า แต่ยังไม่มั่นใจว่าเป็นคำอะไร — แตะ [?] เพื่อบอกคำที่ทำจริง`) : "ไม่พบท่ามือในวิดีโอนี้"}
      </p>
      <Words r={r} onTeal vocab={v.vocab} minP={v.minP} edit={w.chips} />
      <SentenceAdjusted text={say ? sentence : ""} onTeal />
      <FaceClass r={r} onTeal minP={v.minP} />
      {c.length > 0 && <div className="cues">{c.map((x) => <span key={x}>{x}</span>)}</div>}
      {!r.server && signs.length > 0 && <Timeline r={r} v={v} />}
      <div className="v-row">
        <div className="say-row">
          {say && <button className={`listen ${speaking ? "on" : ""}`} onClick={() => v.say(r, true)} disabled={speaking}>
            <Ic n="speaker-teal" />{speaking ? "กำลังพูด…" : "ฟังเสียง"}</button>}
          {signs.length > 0 && <AdjustButtons w={w} />}
        </div>
        <Timing r={r} />
      </div>
      {w.dirty && <small className="adjust-hint">แก้คำแล้ว — กด “ปรับคำ” เพื่อใช้กับประโยคและเสียง</small>}
    </article>
  );
}

/** Each sign's stretch of the clip: tap → the clip plays that stretch (overlay on, nothing re-sent). */
function Timeline({ r, v }: { r: VideoResult; v: VideoEngine }) {
  const signs = useSigns(r);
  const dur = Math.max(r.duration_s || 0, ...signs.map((s) => s.t1), 0.1);
  return (
    <div className="v-tl" aria-label="ช่วงเวลาของแต่ละคำ">
      <div className="v-tl-track">
        {signs.map((s, i) => (
          <button key={i} className={`v-tl-seg ${s.status === "accepted" ? "ok" : "low"}`} style={{ left: `${(s.t0 / dur) * 100}%`, width: `${Math.max(2, ((s.t1 - s.t0) / dur) * 100)}%` }}
            title={`${s.word || "[?]"} · ${(r.offset_s + s.t0).toFixed(1)}–${(r.offset_s + s.t1).toFixed(1)} วิ — แตะเพื่อเล่นช่วงนี้`}
            onClick={() => v.replay(r.offset_s + s.t0, r.offset_s + s.t1)} disabled={v.phase !== "done"}>
            <span>{s.status === "accepted" || (s.p ?? 0) >= v.minP ? s.word : "[?]"}</span>
          </button>
        ))}
      </div>
      <small>แตะช่วงคำเพื่อดูท่านั้นในวิดีโออีกครั้ง</small>
    </div>
  );
}

function Timing({ r }: { r: VideoResult }) {
  const server = r.timings_ms?.total_ms;
  const parts = [
    r.wait_ms != null && `รอผลหลังคลิปจบ ${(r.wait_ms / 1000).toFixed(1)} วิ${r.early ? " (ส่งล่วงหน้า)" : ""}`,
    server != null && `เซิร์ฟเวอร์ ${(server / 1000).toFixed(1)} วิ`,
    r.frames_n != null && `${r.frames_n} เฟรม`,
  ].filter(Boolean);
  return parts.length ? <small className="v-timing">{parts.join(" · ")}</small> : null;
}

function Previous({ r, v }: { r: VideoResult; v: VideoEngine }) {
  const { words: text, sentence } = cardText(r, v.minP, v.pronoun);
  const n = useSigns(r).length;
  return (
    <article className="prev">
      <span className="cap">{r.title ?? "วิดีโอ"}{r.edit ? " · แก้ไขแล้ว" : ""}
        {sayable(sentence) && <button onClick={() => v.say(r, true)}>ฟังอีกครั้ง</button>}</span>
      <p className="sentence">{text ? <Sentence text={text} /> : n ? `ยังไม่มั่นใจ ${n} ท่า` : "ไม่พบท่ามือ"}</p>
      <Words r={r} vocab={v.vocab} minP={v.minP} edit={r.edit} />
      <SentenceAdjusted text={sayable(sentence) ? sentence : ""} />
      <FaceClass r={r} perWord={false} />
    </article>
  );
}
