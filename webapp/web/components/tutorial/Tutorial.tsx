"use client";
// First-visit tutorial of /sign. Section 1 — how this page works (the page, live mode, start-stop mode, where video upload is);
// section 2 — the vocabulary as four class cards. Opens by itself once per browser; afterwards it lives in the round button at the
// bottom right (the same element: the dialog folds into the button and unfolds from it). UI only — it never touches the camera or
// the sign engine.
import Link from "next/link";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import Portal from "../Portal";
import Signer, { loadSvg } from "./Signer";
import VocabTiers from "./VocabTiers";
import { loadVocabTiers } from "@/lib/vocabTiers";
import "./tutorial.css";

const SEEN_KEY = "thaislm.tutorial";
const SEEN_VALUE = "seen-v1";
const EASE = [0.22, 1, 0.36, 1] as const;

type Step = { id: "intro" | "live" | "manual" | "video" | "vocab"; section: 0 | 1 };
const STEPS: Step[] = [
  { id: "intro", section: 0 }, { id: "live", section: 0 }, { id: "manual", section: 0 }, { id: "video", section: 0 }, { id: "vocab", section: 1 },
];
const SECTIONS = ["วิธีใช้หน้านี้", "คลังคำศัพท์"];

export default function Tutorial() {
  const [open, setOpen] = useState(false);
  const [step, setStep] = useState(0);
  const [dir, setDir] = useState(1);
  const [nudge, setNudge] = useState(false);          // the “Tutorial?” bubble beside the button
  const [ready, setReady] = useState(false);          // mounted (localStorage known): avoids a flash of the button on the first visit
  const launcher = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    let seen = false;
    try { seen = localStorage.getItem(SEEN_KEY) === SEEN_VALUE; } catch { /* storage blocked: show it, but do not insist */ }
    const force = new URLSearchParams(window.location.search).has("tutorial");
    setReady(true);
    if (!seen || force) {
      const t = window.setTimeout(() => setOpen(true), 450);
      return () => window.clearTimeout(t);
    }
  }, []);

  useEffect(() => { if (open) loadVocabTiers().catch(() => { /* retried inside section 2 */ }); }, [open]);
  useEffect(() => { if (open) loadSvg().catch(() => { /* retried when the signer mounts */ }); }, [open]);

  const close = useCallback(() => {
    try { localStorage.setItem(SEEN_KEY, SEEN_VALUE); } catch { /* ignore */ }
    setOpen(false);
    setNudge(true);
    window.setTimeout(() => launcher.current?.focus({ preventScroll: true }), 50);
  }, []);
  useEffect(() => {
    if (!nudge) return;
    const t = window.setTimeout(() => setNudge(false), 6500);
    return () => window.clearTimeout(t);
  }, [nudge]);

  const go = useCallback((to: number) => {
    const n = Math.max(0, Math.min(STEPS.length - 1, to));
    setDir(n >= step ? 1 : -1);
    setStep(n);
  }, [step]);
  const reopen = () => { setNudge(false); setStep(0); setDir(1); setOpen(true); };

  if (!ready) return null;
  return (
    <MotionConfig reducedMotion="user">
      <Portal>
        <AnimatePresence initial={false}>
          {open ? (
            <Dialog key="dialog" step={step} dir={dir} go={go} close={close} />
          ) : (
            <motion.div key="launcher" className="tut-launch-wrap" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, transition: { duration: .12 } }}>
              <AnimatePresence>
                {nudge && (
                  <motion.button type="button" className="tut-nudge" onClick={reopen}
                    initial={{ opacity: 0, x: 12, scale: .92 }} animate={{ opacity: 1, x: 0, scale: 1 }} exit={{ opacity: 0, x: 8, scale: .96 }}
                    transition={{ delay: .45, duration: .35, ease: EASE }}>
                    <b>Tutorial?</b><span>ดูวิธีใช้อีกครั้งได้ที่นี่</span>
                  </motion.button>
                )}
              </AnimatePresence>
              <motion.button ref={launcher} type="button" layoutId="tut-shell" className="tut-launch" onClick={reopen}
                aria-label="เปิดคู่มือการใช้งาน (Tutorial)" title="Tutorial" style={{ borderRadius: 999 }}
                onMouseEnter={() => setNudge(true)} transition={{ type: "spring", stiffness: 260, damping: 30 }}>
                <motion.span className="tut-launch-ic" initial={{ opacity: 0, scale: .6 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: .25 }}>
                  <LauncherIcon />
                </motion.span>
              </motion.button>
            </motion.div>
          )}
        </AnimatePresence>
      </Portal>
    </MotionConfig>
  );
}

function Dialog({ step, dir, go, close }: { step: number; dir: number; go: (n: number) => void; close: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  const s = STEPS[step];
  const last = step === STEPS.length - 1;
  const firstOfSection = STEPS.findIndex((x) => x.section === s.section);
  const inSection = STEPS.filter((x) => x.section === s.section);
  const spot = useSpotlight(s.id === "video" ? 'a.nav[href="/video"]' : null);

  // keyboard: Esc closes, ←/→ step (not while typing in the search box), Tab stays inside the dialog
  useEffect(() => {
    box.current?.focus({ preventScroll: true });
    const html = document.documentElement, prevOverflow = html.style.overflow;
    html.style.overflow = "hidden";
    return () => { html.style.overflow = prevOverflow; };
  }, []);
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement | null)?.closest("input, textarea, select");
      if (e.key === "Escape") { e.preventDefault(); close(); return; }
      if (!typing && e.key === "ArrowRight") go(step + 1);
      if (!typing && e.key === "ArrowLeft") go(step - 1);
      if (e.key === "Tab" && box.current) {
        const f = box.current.querySelectorAll<HTMLElement>('button:not([disabled]), a[href], input, [tabindex]:not([tabindex="-1"])');
        if (!f.length) return;
        const a = f[0], z = f[f.length - 1];
        if (e.shiftKey && (document.activeElement === a || document.activeElement === box.current)) { e.preventDefault(); z.focus(); }
        else if (!e.shiftKey && document.activeElement === z) { e.preventDefault(); a.focus(); }
      }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [step, go, close]);

  return (
    <div className="tut-root">
      <motion.div className="tut-scrim" onClick={close} aria-hidden
        style={spot ? { clipPath: holePath(spot) } : undefined}
        initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: .25 }} />
      <AnimatePresence>
        {spot && (
          <motion.div key="spot" className="tut-spot" aria-hidden
            style={{ left: spot.x - 6, top: spot.y - 6, width: spot.w + 12, height: spot.h + 12 }}
            initial={{ opacity: 0, scale: 1.25 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }} transition={{ duration: .35, ease: EASE }}>
            <span className="tut-spot-label" data-side={spot.x + spot.w + 230 < window.innerWidth ? "right" : "below"}>แปลวิดีโออยู่ตรงนี้</span>
          </motion.div>
        )}
      </AnimatePresence>
      <motion.div ref={box} layoutId="tut-shell" className={`tut-dialog ${s.section === 1 ? "wide" : ""} ${s.id === "video" ? "beside" : ""}`}
        role="dialog" aria-modal="true" aria-labelledby="tut-title" tabIndex={-1} style={{ borderRadius: 30 }}
        transition={{ type: "spring", stiffness: 260, damping: 30 }}>
        <motion.div className="tut-inner" initial={{ opacity: 0 }} animate={{ opacity: 1, transition: { delay: .12, duration: .25 } }} exit={{ opacity: 0, transition: { duration: .08 } }}>
          <header className="tut-top">
            <nav className="tut-sections" aria-label="ส่วนของคู่มือ">
              {SECTIONS.map((name, i) => {
                const steps = STEPS.map((x, j) => ({ ...x, j })).filter((x) => x.section === i);
                const done = steps.filter((x) => x.j <= step).length / steps.length;
                return (
                  <button key={name} type="button" className={`tut-sec ${s.section === i ? "on" : ""}`} onClick={() => go(steps[0].j)} aria-current={s.section === i ? "step" : undefined}>
                    <span className="n">{i + 1}</span>{name}
                    <span className="bar" aria-hidden><motion.i initial={false} animate={{ scaleX: done }} transition={{ duration: .4, ease: EASE }} /></span>
                  </button>
                );
              })}
            </nav>
            <button type="button" className="tut-x" onClick={close} aria-label="ปิดคู่มือ">ข้าม<span aria-hidden>×</span></button>
          </header>

          <div className="tut-body">
            <AnimatePresence mode="wait" custom={dir} initial={false}>
              <motion.div key={s.id} className={`tut-step tut-${s.id}`} custom={dir}
                variants={{ in: (d: number) => ({ opacity: 0, x: 28 * d }), on: { opacity: 1, x: 0 }, out: (d: number) => ({ opacity: 0, x: -20 * d }) }}
                initial="in" animate="on" exit="out" transition={{ duration: .26, ease: EASE }}>
                <StepView id={s.id} close={close} />
              </motion.div>
            </AnimatePresence>
          </div>

          <footer className="tut-foot">
            <div className="tut-dots" aria-label={`ขั้นที่ ${step - firstOfSection + 1} จาก ${inSection.length} ของ ${SECTIONS[s.section]}`}>
              {STEPS.map((x, j) => (
                <button key={x.id} type="button" className={`${j === step ? "on" : ""} ${x.section === 1 ? "s2" : ""}`} onClick={() => go(j)} aria-label={`ไปขั้นที่ ${j + 1}`} />
              ))}
            </div>
            <div className="tut-nav">
              {step > 0 && <button type="button" className="btn secondary sm" onClick={() => go(step - 1)}>ย้อนกลับ</button>}
              {last
                ? <button type="button" className="btn sm" onClick={close}>เสร็จสิ้น</button>
                : <button type="button" className="btn sm" onClick={() => go(step + 1)}>{STEPS[step + 1].section !== s.section ? "ถัดไป: คลังคำศัพท์" : "ถัดไป"}</button>}
            </div>
          </footer>
        </motion.div>
      </motion.div>
    </div>
  );
}

function StepView({ id, close }: { id: Step["id"]; close: () => void }) {
  const [replay, setReplay] = useState(0);
  if (id === "intro") return (
    <div className="tut-split">
      <div className="tut-media intro" aria-hidden>
        <IntroArt />
      </div>
      <div className="tut-copy">
        <span className="tut-kicker">ยินดีต้อนรับสู่ Sign2Say</span>
        <h2 id="tut-title">หน้านี้แปลภาษามือไทยจากกล้อง เป็นข้อความและเสียงพูด</h2>
        <p>ทำภาษามือหน้ากล้อง ระบบอ่านท่าแล้วแสดงเป็นประโยค พร้อมอ่านออกเสียงให้คนที่คุยด้วยฟัง ใช้กล้องได้ 2 แบบ:</p>
        <ul className="tut-modes">
          <li><b>โหมดสด</b><span>แปลต่อเนื่อง ไม่ต้องกดปุ่ม</span></li>
          <li><b>บันทึกเอง</b><span>กดเริ่มและหยุดเองทีละประโยค</span></li>
        </ul>
        <p className="tut-fine">ภาพจากกล้องประมวลผลในเบราว์เซอร์ ส่งไปเซิร์ฟเวอร์เฉพาะจุดตำแหน่งร่างกาย ไม่ส่งวิดีโอ</p>
      </div>
    </div>
  );
  if (id === "live" || id === "manual") {
    const live = id === "live";
    return (
      <div className="tut-split">
        <div className="tut-media">
          <Signer kind={live ? "live" : "manual"} replayKey={replay} label={live ? "ตัวอย่างโหมดสด" : "ตัวอย่างโหมดบันทึกเอง"} />
          <button type="button" className="tut-replay" onClick={() => setReplay((n) => n + 1)}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M3 12a9 9 0 1 0 3-6.7" /><path d="M3 4v5h5" /></svg>
            เล่นใหม่
          </button>
        </div>
        <div className="tut-copy">
          <span className="tut-kicker">{live ? "โหมดที่ 1 · Real-time" : "โหมดที่ 2 · Start-Stop"}</span>
          <h2 id="tut-title">{live ? "โหมดสด: ทำท่าแล้วลดมือ ระบบแปลให้เอง" : "บันทึกเอง: กดเริ่ม ทำท่า กดหยุด แล้วกดแปล"}</h2>
          <ol className="tut-list">
            {(live ? [
              ["ยืนห่างกล้องราว 1–1.5 เมตร", "ให้เห็นตัวถึงเอว มือทั้งสองข้างอยู่ในกรอบ ถ้าใกล้เกินไประบบจะเตือน"],
              ["ยกมือเพื่อเริ่ม", "ทำภาษามือเป็นประโยค เว้นจังหวะสั้น ๆ ระหว่างคำ คำที่อ่านได้จะขึ้นใต้ภาพ"],
              ["ลดมือเมื่อจบประโยค", "ระบบแปลและอ่านออกเสียง แล้วทำประโยคต่อไปได้ทันที"],
            ] : [
              ["กด “เริ่มบันทึก”", "เลือกแท็บ “บันทึกเอง” ใต้กล้อง แล้วกดเริ่มเมื่อพร้อม"],
              ["ทำภาษามือหนึ่งประโยค แล้วกด “หยุดบันทึก”", "ยืนห่างกล้องราว 1–1.5 เมตร เหมือนโหมดสด"],
              ["กด “แปลท่าที่บันทึก”", "รอผลการแปลและเสียงอ่าน ถ้ายังไม่ตรง กด “บันทึกใหม่” ได้"],
            ]).map(([b, t]) => <li key={b}><b>{b}</b><span>{t}</span></li>)}
          </ol>
          <p className="tut-sum">{live
            ? "เหมาะกับการคุยต่อเนื่อง ไม่ต้องแตะปุ่มระหว่างคุย"
            : "เหมาะกับการทดสอบทีละประโยค หรือเมื่ออยากคุมจังหวะเอง"}</p>
        </div>
      </div>
    );
  }
  if (id === "video") return (
    <div className="tut-split">
      <div className="tut-media file" aria-hidden>
        <div className="tut-file">
          <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="5" width="18" height="14" rx="3" /><path d="M10 9.5v5l4.5-2.5z" fill="currentColor" /></svg>
          <span>ไฟล์วิดีโอทั่วไป เช่น .mp4 .mov .webm</span>
        </div>
      </div>
      <div className="tut-copy">
        <span className="tut-kicker">มีคลิปอยู่แล้ว?</span>
        <h2 id="tut-title">แปลจากไฟล์วิดีโอ อยู่ในเมนู “แปลวิดีโอ”</h2>
        <p>อัปโหลดคลิปภาษามือ ระบบแปลทั้งคลิปให้ เหมาะกับคลิปที่ถ่ายไว้แล้ว หรือเมื่อไม่สะดวกใช้กล้อง</p>
        <p className="tut-fine">คลิปที่แปลได้ดีที่สุด: หนึ่งประโยคต่อคลิป เห็นตัวถึงเอว มือทั้งสองข้างอยู่ในกรอบ แสงพอ</p>
        <Link href="/video" className="btn secondary sm tut-go" onClick={close}>ไปหน้าแปลวิดีโอ</Link>
      </div>
    </div>
  );
  return (
    <div className="tut-vocab">
      <div className="tut-copy head">
        <span className="tut-kicker">ส่วนที่ 2</span>
        <h2 id="tut-title">คลังคำศัพท์: ระบบอ่านคำไหนได้ดีแค่ไหน</h2>
      </div>
      <VocabTiers />
    </div>
  );
}

/** The bounding box of the first visible element matching the selector, kept current on resize / scroll. */
function useSpotlight(selector: string | null) {
  const [r, setR] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  useLayoutEffect(() => {
    if (!selector) { setR(null); return; }
    const find = () => {
      const el = Array.from(document.querySelectorAll<HTMLElement>(selector)).find((e) => e.getClientRects().length > 0 && e.getBoundingClientRect().width > 0);
      if (!el) { setR(null); return; }
      const b = el.getBoundingClientRect();
      setR({ x: b.left, y: b.top, w: b.width, h: b.height });
    };
    find();
    window.addEventListener("resize", find);
    window.addEventListener("scroll", find, true);
    return () => { window.removeEventListener("resize", find); window.removeEventListener("scroll", find, true); };
  }, [selector]);
  return r;
}

/** the scrim with a rounded hole over the highlighted menu item (even-odd path) */
function holePath(r: { x: number; y: number; w: number; h: number }) {
  const p = 6, x = r.x - p, y = r.y - p, w = r.w + 2 * p, h = r.h + 2 * p, k = 14;
  const W = window.innerWidth, H = window.innerHeight;
  return `path(evenodd, "M0 0H${W}V${H}H0Z M${x + k} ${y}H${x + w - k}A${k} ${k} 0 0 1 ${x + w} ${y + k}V${y + h - k}A${k} ${k} 0 0 1 ${x + w - k} ${y + h}H${x + k}A${k} ${k} 0 0 1 ${x} ${y + h - k}V${y + k}A${k} ${k} 0 0 1 ${x + k} ${y}Z")`;
}

/** The welcome picture: the page in miniature — camera, the two mode tabs, a result — assembling once. */
function IntroArt() {
  const d = (i: number) => ({ initial: { opacity: 0, y: 12 }, animate: { opacity: 1, y: 0 }, transition: { delay: .15 + i * .12, duration: .45, ease: EASE } });
  return (
    <div className="tut-mini">
      <motion.div className="cam" {...d(0)}>
        <span className="pill"><i />กำลังทำท่า</span>
        <svg viewBox="0 0 120 90" className="who" aria-hidden>
          <circle cx="60" cy="30" r="13" fill="#e9f6f6" />
          <path d="M38 90 Q38 52 60 50 Q82 52 82 90 Z" fill="#4fa0a0" />
          <path d="M44 62 Q52 50 58 56" stroke="#8ccaca" strokeWidth="7" strokeLinecap="round" fill="none" />
          <path d="M76 62 Q70 48 64 52" stroke="#8ccaca" strokeWidth="7" strokeLinecap="round" fill="none" />
          <circle cx="58" cy="56" r="4.5" fill="#f3f9f9" /><circle cx="64" cy="52" r="4.5" fill="#f3f9f9" />
        </svg>
      </motion.div>
      <motion.div className="tabs" {...d(1)}><span className="on"><i />โหมดสด</span><span>บันทึกเอง</span></motion.div>
      <motion.div className="res" {...d(2)}><small>ผลล่าสุด</small><b>สวัสดี ยินดี รู้จัก</b></motion.div>
      <motion.div className="up" {...d(3)}>แปลวิดีโอ: อีกเมนู</motion.div>
    </div>
  );
}

function LauncherIcon() {
  // a speech bubble with a small hand-wave mark: “show me how”
  return (
    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M21 12a8 8 0 0 1-11.8 7L4 20.5l1.5-4.6A8 8 0 1 1 21 12Z" />
      <path d="M9.6 9.6a2.5 2.5 0 1 1 3.4 2.3c-.6.3-1 .8-1 1.5v.4" />
      <circle cx="12" cy="16.6" r=".6" fill="currentColor" />
    </svg>
  );
}
