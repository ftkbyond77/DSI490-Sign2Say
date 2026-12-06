"use client";
// /speak advanced settings: which voice model speaks (Local V4 by default, or the OpenAI realtime voice), the local sampler's steps (NFE),
// and — for OpenAI — a swipeable carousel of its voices with a stored demo each (no API call to listen).
import { useCallback, useEffect, useRef, useState } from "react";
import Portal from "@/components/Portal";
import type { Voice } from "@/lib/api";
import { DEMO_TEXT, NFE_DEFAULT, NFE_STEPS, OA_MODEL, OA_VOICES, playDemo, type SpeakSettings } from "@/lib/speakEngine";
import { playbackLevel, stopPlayback, unlockPlayer } from "@/lib/ttsPlayer";
import VoiceGlyph from "./VoiceGlyph";

type Props = { open: boolean; onClose: () => void; s: SpeakSettings; set: (s: SpeakSettings) => void; gender: Voice; setGender: (v: Voice) => void;
  oaOk: boolean | null; busy: boolean };

export default function AdvancedSheet({ open, onClose, s, set, gender, setGender, oaOk, busy }: Props) {
  const panel = useRef<HTMLDivElement>(null);
  const back = useRef<Element | null>(null);
  useEffect(() => {
    if (!open) return;
    back.current = document.activeElement;
    const t = window.setTimeout(() => panel.current?.querySelector<HTMLElement>("[data-first]")?.focus(), 30);
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", key);
    document.documentElement.classList.add("spk-noscroll");
    return () => {
      window.clearTimeout(t); window.removeEventListener("keydown", key);
      document.documentElement.classList.remove("spk-noscroll");
      (back.current as HTMLElement | null)?.focus?.();
    };
  }, [open, onClose]);
  if (!open) return null;
  const nfeI = Math.max(0, NFE_STEPS.indexOf(s.nfe));
  return (
    <Portal>
      <div className="adv-backdrop" onClick={onClose} />
      <div className="adv-sheet" role="dialog" aria-modal="true" aria-labelledby="adv-title" ref={panel}>
        <div className="adv-grip" aria-hidden />
        <header className="adv-head">
          <h2 id="adv-title">ตั้งค่าเสียงขั้นสูง</h2>
          <button className="adv-x" onClick={onClose} aria-label="ปิด">×</button>
        </header>

        <div className="adv-models" role="radiogroup" aria-label="โมเดลเสียง">
          <button role="radio" aria-checked={s.engine === "local"} data-first={s.engine === "local" || undefined} className={`adv-model ${s.engine === "local" ? "on" : ""}`}
            onClick={() => set({ ...s, engine: "local" })}>
            <svg viewBox="0 0 40 40" width="40" height="40" aria-hidden><rect x="9" y="9" width="22" height="22" rx="5" fill="currentColor" opacity=".15" />
              <rect x="14" y="14" width="12" height="12" rx="2.5" fill="currentColor" />
              <path d="M14 5v4M20 5v4M26 5v4M14 31v4M20 31v4M26 31v4M5 14h4M5 20h4M5 26h4M31 14h4M31 20h4M31 26h4" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>
            <span><b>Local · V4</b><small>บนเครื่องนี้ · ฟรี · ข้อความไม่ออกนอกระบบ</small></span>
          </button>
          <button role="radio" aria-checked={s.engine === "openai"} data-first={s.engine === "openai" || undefined} disabled={oaOk === false} className={`adv-model ${s.engine === "openai" ? "on" : ""}`}
            onClick={() => set({ ...s, engine: "openai" })}>
            <svg viewBox="0 0 40 40" width="40" height="40" aria-hidden><path d="M12 29h17a7 7 0 0 0 1-14 9 9 0 0 0-17-1 7.5 7.5 0 0 0-1 15z" fill="currentColor" opacity=".15" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
              <path d="M16 22v-2M19.5 24v-6M23 22v-2" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" /></svg>
            <span><b>OpenAI API</b><small>{oaOk === false ? "ยังไม่ได้ตั้ง OPENAI_API_KEY บนเซิร์ฟเวอร์" : `${OA_MODEL} · ผ่านอินเทอร์เน็ต`}</small></span>
          </button>
        </div>

        {s.engine === "local" ? (
          <section className="adv-local">
            <div className="adv-row"><h3>ความละเอียดของเสียง (NFE)</h3><output className="nfe-val">{s.nfe}{s.nfe === NFE_DEFAULT && <i>ค่าเริ่มต้น</i>}</output></div>
            <input type="range" className="nfe" min={0} max={NFE_STEPS.length - 1} step={1} value={nfeI} aria-label="NFE" aria-valuetext={`${s.nfe} steps`}
              style={{ "--p": `${(nfeI / (NFE_STEPS.length - 1)) * 100}%` } as React.CSSProperties}
              onChange={(e) => set({ ...s, nfe: NFE_STEPS[Number(e.target.value)] })} />
            <div className="nfe-ticks" aria-hidden>{NFE_STEPS.map((n, i) => <span key={n} className={i === nfeI ? "on" : ""}>{n}</span>)}</div>
            <div className="adv-row muted"><span>← ตอบเร็วขึ้น</span><span>เนียนขึ้น แต่ช้าลง →</span></div>
            {s.nfe !== NFE_DEFAULT && <button className="adv-reset" onClick={() => set({ ...s, nfe: NFE_DEFAULT })}>คืนค่าเริ่มต้น (12)</button>}
            <p className="adv-note">เลือกเสียงชาย/หญิงได้ที่หน้าหลัก · อารมณ์จากสีหน้าใช้ได้ทั้งสองโมเดล</p>
          </section>
        ) : (
          <section className="adv-oa">
            <div className="adv-row">
              <h3>เลือกเสียง</h3>
              <div className="adv-gender" role="tablist" aria-label="เพศของเสียง">
                {(["male", "female"] as const).map((g) => (
                  <button key={g} role="tab" aria-selected={gender === g} className={gender === g ? "on" : ""} onClick={() => setGender(g)}>{g === "male" ? "ชาย" : "หญิง"}</button>
                ))}
              </div>
            </div>
            <Carousel key={gender} gender={gender} selected={s.oa[gender]} busy={busy}
              onPick={(id) => set({ ...s, oa: { ...s.oa, [gender]: id } })} />
            <p className="adv-note">แตะ ▶ เพื่อฟังตัวอย่าง “{DEMO_TEXT}” (บันทึกไว้แล้ว ไม่เรียก API) · ตอนใช้งานจริงจะส่งข้อความของคุณไปที่ OpenAI</p>
          </section>
        )}

        <footer className="adv-foot"><button className="btn spk-done" onClick={onClose}>เสร็จ</button></footer>
      </div>
    </Portal>
  );
}

/** Swipe / drag / arrow-key carousel; the card nearest the centre is the focus (scaled up), tapping a card chooses it. */
function Carousel({ gender, selected, onPick, busy }: { gender: Voice; selected: string; onPick: (id: string) => void; busy: boolean }) {
  const voices = OA_VOICES.filter((v) => v.gender === gender);
  const track = useRef<HTMLDivElement>(null);
  const [demo, setDemo] = useState<string | null>(null);
  const drag = useRef<{ x: number; left: number; moved: boolean } | null>(null);
  const raf = useRef(0);
  const dragged = useRef(false);                         // a mouse drag ends with a click: that click must not pick a card

  const layout = useCallback(() => {                    // each card's distance from the centre → --d (0 centre … 1 one card away)
    const t = track.current; if (!t) return;
    const mid = t.scrollLeft + t.clientWidth / 2;
    t.querySelectorAll<HTMLElement>(".vcard").forEach((c) => {
      const d = (c.offsetLeft + c.offsetWidth / 2 - mid) / c.offsetWidth;
      c.style.setProperty("--d", String(Math.max(-1.6, Math.min(1.6, d))));
      c.style.setProperty("--ad", String(Math.min(1.6, Math.abs(d))));
    });
  }, []);
  const center = useCallback((id: string, smooth = true) => {
    const t = track.current, c = t?.querySelector<HTMLElement>(`[data-v="${id}"]`);
    if (t && c) t.scrollTo({ left: c.offsetLeft + c.offsetWidth / 2 - t.clientWidth / 2, behavior: smooth ? "smooth" : "auto" });
  }, []);
  useEffect(() => { center(selected, false); layout(); }, []);  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { cancelAnimationFrame(raf.current); stopPlayback(); }, []);

  const step = (dir: number) => {
    const i = voices.findIndex((v) => v.id === selected), n = voices[Math.max(0, Math.min(voices.length - 1, i + dir))];
    onPick(n.id); center(n.id);
  };
  const play = (id: string) => {
    if (busy) return;
    unlockPlayer();
    if (demo === id) { stopPlayback(); setDemo(null); return; }
    setDemo(id);
    const el = track.current?.querySelector<HTMLElement>(`[data-v="${id}"]`);
    const tick = () => { el?.style.setProperty("--lv", playbackLevel().toFixed(3)); raf.current = requestAnimationFrame(tick); };
    cancelAnimationFrame(raf.current);
    playDemo(id, () => { raf.current = requestAnimationFrame(tick); })
      .catch(() => { /* demo file missing: nothing to play */ })
      .finally(() => { cancelAnimationFrame(raf.current); el?.style.setProperty("--lv", "0"); setDemo((d) => (d === id ? null : d)); });
  };

  return (
    <div className="vcar">
      <button className="vcar-arrow l" onClick={() => step(-1)} aria-label="เสียงก่อนหน้า" disabled={voices[0].id === selected}>‹</button>
      <div ref={track} className="vcar-track" role="listbox" aria-label="เสียง OpenAI" tabIndex={0}
        onScroll={() => requestAnimationFrame(layout)}
        onKeyDown={(e) => { if (e.key === "ArrowRight") { e.preventDefault(); step(1); } else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); } }}
        onPointerDown={(e) => { if (e.pointerType !== "mouse") return; drag.current = { x: e.clientX, left: track.current!.scrollLeft, moved: false }; }}
        onPointerMove={(e) => {
          const d = drag.current; if (!d) return;
          const dx = e.clientX - d.x;
          if (Math.abs(dx) > 5 && !d.moved) { d.moved = true; track.current!.classList.add("dragging"); }
          if (d.moved) track.current!.scrollLeft = d.left - dx;
        }}
        onPointerUp={() => { const d = drag.current; drag.current = null; track.current?.classList.remove("dragging"); if (d?.moved) { dragged.current = true; setTimeout(() => { dragged.current = false; }, 0); } }}
        onPointerLeave={() => { if (drag.current) { drag.current = null; track.current?.classList.remove("dragging"); } }}
        onClickCapture={(e) => { if (dragged.current) e.stopPropagation(); }}>
        <span className="vcar-pad" aria-hidden />
        {voices.map((v) => {
          const on = v.id === selected, talking = demo === v.id;
          return (
            <div key={v.id} data-v={v.id} role="option" aria-selected={on} className={`vcard ${on ? "on" : ""} ${talking ? "talking" : ""}`}
              onClick={() => { onPick(v.id); center(v.id); }}>
              <div className="vcard-face"><VoiceGlyph id={v.id} size={92} />{on && <span className="vcard-check" aria-hidden>✓</span>}</div>
              <b>{v.name}</b>
              <small>{v.feel}</small>
              <button className="vcard-play" onClick={(e) => { e.stopPropagation(); play(v.id); }} disabled={busy}
                aria-label={talking ? `หยุดตัวอย่าง ${v.name}` : `ฟังตัวอย่างเสียง ${v.name}`}>
                {talking ? <span className="vcard-sq" aria-hidden /> : <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden><path d="M8 5.5v13l11-6.5z" fill="currentColor" /></svg>}
                {talking ? "หยุด" : "ฟัง"}
              </button>
            </div>
          );
        })}
        <span className="vcar-pad" aria-hidden />
      </div>
      <button className="vcar-arrow r" onClick={() => step(1)} aria-label="เสียงถัดไป" disabled={voices[voices.length - 1].id === selected}>›</button>
    </div>
  );
}
