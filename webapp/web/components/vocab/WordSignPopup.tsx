"use client";
// คลังคำ → tap a word → this popup: the 3D avatar signs that one word right here (no page change). Deliberately small next to /text:
// play / pause, play again, previous / next word, close, and the character picker — nothing else. /text keeps all its own options.
// The popup stays mounted (hidden) for a while after it is closed, so the next word does not load the character again.
import { useCallback, useEffect, useRef, useState } from "react";
import AvatarStage from "@/components/avatar/AvatarStage";
import Portal from "@/components/Portal";
import { api, type Result } from "@/lib/t2s/api";
import { useAvatar } from "@/lib/t2s/useAvatar";
import "./word-popup.css";

type Props = {
  word: string | null;          // the word to sign; null = closed (kept warm, hidden)
  nonce: number;                // bumps on every tap, so tapping the same word again plays it again
  hasPrev: boolean; hasNext: boolean;
  onPrev: () => void; onNext: () => void; onClose: () => void;
};

const cache = new Map<string, Result>();  // `${avatar}|${word}` → result (per page visit; a word is the same motion every time)

// Portal fills its node one effect later, and useAvatar builds its canvas on mount — so the hook lives in a child rendered INSIDE the portal
export default function WordSignPopup(p: Props) {
  return <Portal><Popup {...p} /></Portal>;
}

function Popup({ word, nonce, hasPrev, hasNext, onPrev, onNext, onClose }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const a = useAvatar(hostRef);
  const aRef = useRef(a); aRef.current = a;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [shown, setShown] = useState<string | null>(null);  // the word whose motion is on stage
  const seq = useRef(0);
  const closeRef = useRef<HTMLButtonElement>(null);
  const open = word !== null;

  // sign the word (once the character is ready). Out-of-order answers are dropped: only the latest tap counts.
  useEffect(() => {
    if (!word || !a.ready) return;
    const id = ++seq.current;
    const key = `${aRef.current.avatarId ?? ""}|${word}`;
    const hit = cache.get(key);
    setError("");
    if (hit) { aRef.current.show(hit, true); setShown(word); setBusy(false); return; }
    setBusy(true);
    api.translate(word, "auto", 1.0, "text", aRef.current.avatarId, "tsl51", null)
      .then((r) => {
        if (id !== seq.current) return;
        cache.set(key, r);
        aRef.current.show(r, true); setShown(word);
      })
      .catch((e) => { if (id === seq.current) setError((e as Error).message || "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้"); })
      .finally(() => { if (id === seq.current) setBusy(false); });
  }, [word, nonce, retry, a.ready]);

  // closed: stop the motion so nothing keeps playing behind the page; a later answer for the old word is ignored
  useEffect(() => {
    if (open) return;
    seq.current++;
    setBusy(false);
    if (aRef.current.playing) aRef.current.toggle();
  }, [open]);

  // keyboard: Esc closes, ← → previous / next word, Space plays again. Not while the character gallery is open (it owns Esc).
  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => {
      if (document.querySelector(".sheet.picker")) return;
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;
      if (e.key === "Escape") { e.preventDefault(); onClose(); }
      else if (e.key === "ArrowLeft" && hasPrev) { e.preventDefault(); onPrev(); }
      else if (e.key === "ArrowRight" && hasNext) { e.preventDefault(); onNext(); }
      else if (e.key === " " && !(t && t.tagName === "BUTTON")) { e.preventDefault(); aRef.current.replay(); }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [open, hasPrev, hasNext, onPrev, onNext, onClose]);

  // while open: the page behind does not scroll, focus moves into the dialog
  useEffect(() => {
    if (!open) return;
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus({ preventScroll: true });
    return () => { document.body.style.overflow = prev; };
  }, [open]);

  const playPause = useCallback(() => { if (!aRef.current.toggle()) aRef.current.replay(); }, []);

  const units = shown === word ? a.current?.ir.units ?? [] : [];
  const kinds = [...new Set(units.map((u) => u.kind))];
  const note = kinds.includes("text") ? "ยังไม่มีท่าของคำนี้ในคลังท่า"
    : kinds.includes("fingerspell") ? "ไม่มีคลิปท่าของคำนี้ — แสดงเป็นการสะกดนิ้วแทน"
    : units.length > 1 ? `ทำเป็น ${units.length} ท่าต่อกัน: ${units.map((u) => u.gloss).join(" · ")}` : "";
  const loading = !a.ready || busy;

  return (
      <div className={`scrim center wsp-scrim ${open ? "" : "off"}`} onClick={onClose} aria-hidden={!open}>
        <div className={`wsp ${units.length > 1 ? "multi" : ""}`} role="dialog" aria-modal="true" aria-label={word ? `ท่าภาษามือของคำว่า ${word}` : "ท่าภาษามือ"} onClick={(e) => e.stopPropagation()}>
          <div className="wsp-head">
            <div className="wsp-title">
              <small>ท่าภาษามือของคำว่า</small>
              <h2 key={word ?? ""}>{word ?? ""}</h2>
            </div>
            <button ref={closeRef} className="wsp-x" onClick={onClose} aria-label="ปิด" title="ปิด (Esc)">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" aria-hidden><path d="M6 6l12 12M18 6L6 18" /></svg>
            </button>
          </div>

          <AvatarStage a={a} hostRef={hostRef}>
            {a.ready && busy && <div className="wsp-busy"><div className="spinner" /><span>กำลังเตรียมท่า…</span></div>}
            {a.ready && error && !busy && (
              <div className="wsp-err" role="alert">
                <span>แสดงท่าไม่สำเร็จ — ตรวจว่าเซิร์ฟเวอร์แปลข้อความทำงานอยู่</span>
                <button onClick={() => setRetry((n) => n + 1)}>ลองอีกครั้ง</button>
              </div>
            )}
          </AvatarStage>

          {note && !busy && !error && <p className="wsp-note">{note}</p>}

          <div className="wsp-bar">
            <button className="wsp-nav" onClick={onPrev} disabled={!hasPrev} aria-label="คำก่อนหน้า" title="คำก่อนหน้า (←)">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M15 6l-6 6 6 6" /></svg>
            </button>
            <div className="wsp-play">
              <button className="play" onClick={playPause} disabled={loading || !!error} aria-label={a.playing ? "หยุดชั่วคราว" : "เล่น"}>
                {a.playing ? <img src="/ui/pause-white.svg" width={22} height={22} alt="" />
                  : <svg viewBox="0 0 24 24" fill="#fff"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z" /></svg>}
              </button>
              <button className="wsp-again" onClick={() => a.replay()} disabled={loading || !!error} title="เล่นซ้ำ (Space)">
                <img src="/ui/replay-teal.svg" width={20} height={20} alt="" />ดูอีกครั้ง
              </button>
            </div>
            <button className="wsp-nav" onClick={onNext} disabled={!hasNext} aria-label="คำถัดไป" title="คำถัดไป (→)">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M9 6l6 6-6 6" /></svg>
            </button>
          </div>
          <p className="wsp-hint">← → เปลี่ยนคำ · Space ดูอีกครั้ง · Esc ปิด</p>
        </div>
      </div>
  );
}
