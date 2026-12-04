"use client";
// The tutorial's signer. Art: public/tutorial/signer.svg (from logo/animation_ui/Sign2Say character animation v2.svg, with its own
// CSS timeline removed and ids prefixed "s2s-"). Its rig -- upper arm .uL/.uR, forearm .fL/.fR, hand .hL/.hR (+ open hand
// .openL/.openR), head .head, expressions .s0-.s5, brows .bL/.bR, gaze .gz -- is driven here from lib/tutorial/story.ts so the
// body acts the tutorial's beats; breathing, hair, blink and drawstrings stay ambient CSS (tutorial.css). The app's own UI
// (status pill, words, button, result) is HTML on top. One rAF loop writes attributes (no React render per frame); paused off
// screen; one still frame for reduced motion.
import { useEffect, useRef, useState } from "react";
import { DURATION, poseAt, pointerAt, uiAt, type Arm, type Kind, type Pose, type Ui } from "@/lib/tutorial/story";

const WORDS = ["ฉัน", "รัก", "เพื่อน"];
const STILL: Record<Kind, number> = { live: 0.5, manual: 0.38 };
const SRC = "/tutorial/signer.svg";

// rig (the art's own numbers): shoulders, upper arm and forearm lengths
const SH = { L: [94, 212], R: [306, 212] } as const;
const UPPER = 168, FORE = 96;
// camera: waist-up shot, and the face when the signer stands too close (same aspect, the stage crops with xMidYMin slice)
const BODY = [-100, 22, 600, 412], FACE = [62, 30, 276, 190];
// per expression (s0 neutral, s1 happy, s2 surprised, s3 thinking): brow lift / tilt and gaze, from the art's own keyframes
const BROW = { neutral: [0, 0], happy: [-3, 0], surprised: [-8, 4], thinking: [1, -6] } as const;
const GAZE = { neutral: [0, 0], happy: [-2, 0.6], surprised: [0, -0.5], thinking: [2.4, -2.4] } as const;
const STATE = { neutral: "s0", happy: "s1", surprised: "s2", thinking: "s3" } as const;

const deg = (r: number) => (r * 180) / Math.PI;
const f1 = (n: number) => Math.round(n * 10) / 10;

let svgText: Promise<string> | null = null;
/** fetch the art once (Tutorial warms it while the intro is read) */
export const loadSvg = () => (svgText ??= fetch(SRC).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.text(); })
  .catch((e) => { svgText = null; throw e; }));

/** two-bone IK in the picture plane; out = which side the elbow bends to (-1 viewer's left, +1 right) */
function ik(sx: number, sy: number, tx: number, ty: number, l1: number, l2: number, out: number) {
  const dx = tx - sx, dy = ty - sy;
  const d = Math.min(Math.max(Math.hypot(dx, dy), Math.abs(l1 - l2) + 1), l1 + l2 - 0.01);
  const a = Math.atan2(dy, dx);
  const A = Math.acos(Math.min(1, Math.max(-1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))));
  const e1 = [sx + l1 * Math.cos(a + A), sy + l1 * Math.sin(a + A)], e2 = [sx + l1 * Math.cos(a - A), sy + l1 * Math.sin(a - A)];
  const E = (e1[0] - e2[0]) * out > 0.5 ? e1 : (e2[0] - e1[0]) * out > 0.5 ? e2 : e1[1] > e2[1] ? e1 : e2;
  const W = [sx + Math.cos(a) * d, sy + Math.sin(a) * d];
  return { E, up: deg(Math.atan2(E[1] - sy, E[0] - sx)), fore: deg(Math.atan2(W[1] - E[1], W[0] - E[0])) };
}

type Rig = {
  svg: SVGSVGElement; sway: Element | null; head: Element | null;
  arm: Record<"L" | "R", { u: Element; f: Element; h: Element; open: SVGElement; closed: SVGElement } | null>;
  states: Record<keyof typeof STATE, SVGElement[]>; others: SVGElement[]; bL: SVGElement[]; bR: SVGElement[]; gaze: SVGElement[];
};

function rig(host: HTMLElement): Rig | null {
  const svg = host.querySelector("svg");
  if (!svg) return null;
  const all = (sel: string) => [...svg.querySelectorAll<SVGElement>(sel)];
  const arm = (s: "L" | "R") => {
    const u = svg.querySelector(`.u${s}`), f = svg.querySelector(`.f${s}`), h = svg.querySelector(`.h${s}`);
    const open = svg.querySelector<SVGElement>(`.open${s}`), closed = open?.previousElementSibling as SVGElement | null;
    return u && f && h && open && closed ? { u, f, h, open, closed } : null;
  };
  return {
    svg, sway: svg.querySelector(".sway"), head: svg.querySelector(".head"), arm: { L: arm("L"), R: arm("R") },
    states: { neutral: all(".s0"), happy: all(".s1"), surprised: all(".s2"), thinking: all(".s3") },
    others: all(".s4, .s5"), bL: all(".bL"), bR: all(".bR"), gaze: all(".gz"),
  };
}

function draw(R: Rig, P: Pose) {
  const z = P.zoom;
  R.svg.setAttribute("viewBox", BODY.map((v, i) => f1(v + (FACE[i] - v) * z)).join(" "));
  R.sway?.setAttribute("transform", `rotate(${f1(P.sway * 0.8)} 200 450)`);
  R.head?.setAttribute("transform", `rotate(${f1(P.sway * 1.6)}) translate(0 ${f1(P.nod * 1.6)})`);
  // face: cross-fade the art's expression sets; brows and eyes follow the weights
  let by = 0, br = 0, gx = 0, gy = 0;
  for (const k of Object.keys(STATE) as (keyof typeof STATE)[]) {
    const w = P.face[k];
    for (const el of R.states[k]) el.style.opacity = String(f1(w * 100) / 100);
    by += BROW[k][0] * w; br += BROW[k][1] * w; gx += GAZE[k][0] * w; gy += GAZE[k][1] * w;
  }
  for (const el of R.bL) el.style.transform = `translateY(${f1(by)}px) rotate(${f1(-br)}deg)`;
  for (const el of R.bR) el.style.transform = `translateY(${f1(by)}px) rotate(${f1(br)}deg)`;
  for (const el of R.gaze) el.setAttribute("transform", `translate(${f1(gx)} ${f1(gy)})`);
  // arms: IK to the wrist target; the art's limbs hang along +y, so CSS-style rotation = direction - 90
  for (const s of ["L", "R"] as const) {
    const a = R.arm[s], h: Arm = P[s];
    if (!a) continue;
    const [sx, sy] = SH[s];
    const k = ik(sx, sy, h.x, h.y, UPPER * h.s, FORE, s === "L" ? -1 : 1);
    a.u.setAttribute("transform", `rotate(${f1(k.up - 90)}) scale(1 ${f1(h.s * 1000) / 1000})`);
    a.f.setAttribute("transform", `translate(${f1(k.E[0] - sx)} ${f1(k.E[1] - sy)}) rotate(${f1(k.fore - 90)})`);
    a.h.setAttribute("transform", `rotate(${f1(h.angle - 90 - k.fore)})`);
    a.open.style.opacity = String(f1(h.open * 100) / 100);
    a.closed.style.opacity = String(f1((1 - h.open) * 100) / 100);
  }
}

export default function Signer({ kind, replayKey, label }: { kind: Kind; replayKey: number; label: string }) {
  const [ui, setUi] = useState<Ui>(() => uiAt(kind, 0));
  const [ready, setReady] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  const timer = useRef<HTMLElement>(null);
  const prog = useRef<HTMLElement>(null);
  const pointer = useRef<HTMLDivElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const t0 = useRef(0);

  useEffect(() => { t0.current = performance.now(); }, [replayKey, kind]);

  useEffect(() => {
    let raf = 0, alive = true, visible = true, lastKey = "";
    let io: IntersectionObserver | null = null;
    loadSvg().then((text) => {
      if (!alive || !host.current) return;
      host.current.innerHTML = text;                     // our own static asset (same origin, no user content)
      const R = rig(host.current);
      if (!R) return;
      for (const el of R.others) el.style.opacity = "0";
      setReady(true);
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        const p = STILL[kind];
        draw(R, poseAt(kind, p, p * DURATION[kind]));
        setUi(uiAt(kind, p));
        return;
      }
      io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
      if (stage.current) io.observe(stage.current);
      const loop = (now: number) => {
        raf = requestAnimationFrame(loop);
        if (!visible || document.hidden) return;
        let ms = now - t0.current, p = (ms % DURATION[kind]) / DURATION[kind];
        if (process.env.NODE_ENV !== "production") {   // dev only: window.__tutP = 0..1 freezes the story at that point (visual checks)
          const forced = (window as unknown as { __tutP?: number }).__tutP;
          if (typeof forced === "number") { p = forced; ms = forced * DURATION[kind]; }
        }
        draw(R, poseAt(kind, p, ms));
        const u = uiAt(kind, p), key = JSON.stringify(u);
        if (key !== lastKey) { lastKey = key; setUi(u); }
        if (timer.current) timer.current.style.transform = `scaleX(${Math.min(1, Math.max(0, (p - 0.11) / 0.465))})`;
        if (prog.current) prog.current.style.transform = `scaleX(${Math.min(1, Math.max(0.03, (p - 0.66) / 0.1))})`;
        if (pointer.current) {
          const q = pointerAt(p);
          pointer.current.style.left = `${q.x}%`; pointer.current.style.top = `${q.y}%`;
          pointer.current.dataset.press = q.press ? "1" : "0";
        }
      };
      raf = requestAnimationFrame(loop);
    }).catch(() => { /* the stage stays a plain backdrop; the overlays and text still explain the mode */ });
    return () => { alive = false; cancelAnimationFrame(raf); io?.disconnect(); };
  }, [kind]);

  return (
    <div className={`tutsig ${kind}`} role="img" aria-label={label}>
      <div ref={stage} className={`stage ${ui.tight ? "tight" : ""} ${ui.status === "rec" ? "rec" : ""}`}>
        <div ref={host} className={`art ${ready ? "ready" : ""}`} aria-hidden />
        <i className="br tl" /><i className="br tr" /><i className="br bl" /><i className="br brr" />
        {ui.dist && <span className={`chip dist ${ui.dist}`}><i />{ui.dist === "near" ? "ใกล้กล้องเกินไป" : "ระยะพอดี · ห่างกล้องราว 1–1.5 ม."}</span>}
        {ui.status && (
          <span className={`chip status ${ui.status}`}>
            <i />{{ wait: "ยกมือเพื่อเริ่ม", sign: "กำลังทำท่า", proc: "กำลังแปล…", rec: "กำลังบันทึก", done: "บันทึกแล้ว" }[ui.status]}
            {ui.status === "rec" && <b className="timer"><em ref={timer} /></b>}
          </span>
        )}
      </div>
      <div className="strip">
        {ui.result ? (
          <span className="result"><b>ฉัน รัก เพื่อน</b>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M4 9h4l5-4v14l-5-4H4z" fill="currentColor" /><path d="M16.5 8.5a5 5 0 0 1 0 7" /><path d="M19 6a8.5 8.5 0 0 1 0 12" /></svg>
          </span>
        ) : kind === "live" ? (
          <span className="words">{WORDS.slice(0, ui.words).map((w) => <span key={w}>{w}</span>)}</span>
        ) : ui.button === "progress" ? (
          <span className="progress"><b><em ref={prog} /></b><small>กำลังแปล…</small></span>
        ) : ui.button ? (
          <span className={`fake-btn ${ui.button}`}>
            {ui.button === "start" ? <><i className="dot" />เริ่มบันทึก</> : ui.button === "stop" ? <><i className="sq" />หยุดบันทึก</> : "แปลท่าที่บันทึก"}
          </span>
        ) : null}
      </div>
      {kind === "manual" && (
        <div ref={pointer} className="pointer" aria-hidden>
          <svg width="22" height="28" viewBox="0 0 18 27"><path d="M1 1 L1 22 L6 17.5 L10 26 L13.5 24.5 L9.5 16 L16 15.5 Z" fill="#14302f" stroke="#fff" strokeWidth="1.8" strokeLinejoin="round" /></svg>
        </div>
      )}
    </div>
  );
}
