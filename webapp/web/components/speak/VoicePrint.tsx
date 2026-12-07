"use client";
// /speak: the stage's background — a "voiceprint": stacked sound lines that rise with the real spectrum of the voice. The lines lift most
// right around the orb (low pitches at its centre, high ones further out, mirrored), so the whole frame looks like it is speaking.
// Round the orb sits a speaker ring of ticks that grow with the same spectrum. Idle: the lines drift gently. Making the voice: a soft bump scans across. Mood colours the ink. Also sets --lv (0..1) on the stage for
// the frame's glow. A 2D canvas, ~1k points a frame; drawn once and left still under prefers-reduced-motion; paused when off screen.
import { useEffect, useRef } from "react";
import { MOOD_COLORS } from "@/lib/moodColors";
import { playbackSpectrum } from "@/lib/ttsPlayer";
import type { OrbPhase } from "./VoiceOrb";

const BINS = 48;                                    // spectrum columns from the centre outwards (≈ 90 Hz … 5.5 kHz)

export default function VoicePrint({ phase, mood }: { phase: OrbPhase; mood: string }) {
  const cv = useRef<HTMLCanvasElement>(null);
  const st = useRef({ phase, ink: MOOD_COLORS.neutral[1] });
  st.current.phase = phase;
  st.current.ink = (MOOD_COLORS[mood] ?? MOOD_COLORS.neutral)[1];

  useEffect(() => {
    const c = cv.current, stage = c?.parentElement;
    if (!c || !stage) return;
    const g = c.getContext("2d");
    if (!g) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let w = 0, h = 0, cx = 0, cy = 0, rr = 0, dpr = 1, raf = 0, seen = true, t0 = performance.now(), busyT = 0;
    const amp = new Float32Array(BINS);              // smoothed spectrum, 0..1
    let lv = 0;

    const fit = () => {
      const r = stage.getBoundingClientRect();
      dpr = Math.min(2, window.devicePixelRatio || 1);
      w = r.width; h = r.height;
      c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
      const orb = stage.querySelector(".orb-wrap")?.getBoundingClientRect();
      cx = orb ? orb.left + orb.width / 2 - r.left : w / 2;
      cy = orb ? orb.top + orb.height / 2 - r.top : h * .35;
      rr = (orb ? orb.width : 200) * .43;                        // just outside the blob
      if (still) draw(0);
    };

    const draw = (now: number) => {
      const t = (now - t0) / 1000, ph = st.current.phase;
      // the spectrum, folded into BINS columns (log-ish: low pitches get more columns)
      const sp = ph === "speaking" ? playbackSpectrum() : null;
      let sum = 0;
      for (let i = 0; i < BINS; i++) {
        let v = 0;
        if (sp) {
          const a = Math.floor(4 + Math.pow(i / BINS, 1.6) * 230), b = Math.max(a + 1, Math.floor(4 + Math.pow((i + 1) / BINS, 1.6) * 230));
          for (let k = a; k < b; k++) v += sp[k];
          v = Math.min(1, v / ((b - a) * 255) * 1.35);
        }
        amp[i] += (v - amp[i]) * (v > amp[i] ? .55 : .12);   // quick rise, slow fall: reads like a speaker cone
        sum += amp[i];
      }
      lv += (sum / BINS * 2.2 - lv) * .2;
      stage.style.setProperty("--lv", Math.min(1, lv).toFixed(3));
      if (ph === "busy") busyT += 1 / 60; else busyT = 0;

      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      const gap = Math.max(13, Math.min(20, h / 26)), rows = Math.ceil(h / gap) + 2, step = 6, reach = Math.max(w * .55, 180);
      const ink = st.current.ink;
      const grad = g.createLinearGradient(0, 0, w, 0);
      const fx = Math.max(0, Math.min(1, cx / w));
      grad.addColorStop(0, "transparent");
      grad.addColorStop(Math.max(0, fx - .42), ink + "22");
      grad.addColorStop(fx, ink);
      grad.addColorStop(Math.min(1, fx + .42), ink + "22");
      grad.addColorStop(1, "transparent");
      g.strokeStyle = grad; g.lineJoin = "round";
      for (let r = 0; r < rows; r++) {
        const y0 = r * gap - gap * .5, dy = (y0 - cy) / (h * .42);
        const near = Math.exp(-dy * dy * 2.2);                       // rows through the orb move most
        g.globalAlpha = .12 + near * .42;
        g.lineWidth = .8 + near * .9;
        g.beginPath();
        for (let x = -step; x <= w + step; x += step) {
          const d = (x - cx) / reach, ad = Math.abs(d);
          const env = Math.exp(-d * d * 3.2);                       // gaussian around the orb
          const bin = Math.min(BINS - 1, Math.floor(ad * BINS * 1.1));
          let lift = amp[bin] * 46 * env * near;
          lift += (Math.sin(x * .018 + t * .9 + r * .7) * .6 + Math.sin(x * .041 - t * 1.3 + r * 1.9) * .4) * (2.2 + near * 1.8);   // idle drift
          if (busyT) {                                               // making the voice: a bump sweeps across, back and forth
            const sx = cx + Math.sin(busyT * 2.4) * reach * .7, bd = (x - sx) / 46;
            lift += Math.exp(-bd * bd) * 16 * near;
          }
          const y = y0 - lift;
          if (x === -step) g.moveTo(x, y); else g.lineTo(x, y);
        }
        g.stroke();
      }
      // the speaker ring: ticks round the orb, low pitches at the top, higher ones down both sides (mirrored); a lit arc sweeps while the voice is made
      const N = 96, rot = t * .04;
      g.strokeStyle = ink; g.lineCap = "round"; g.lineWidth = rr > 80 ? 2 : 1.5;
      for (let i = 0; i < N; i++) {
        const k = i < N / 2 ? i : N - i, bin = Math.min(BINS - 1, Math.floor(k / (N / 2) * BINS * .8));
        const a = i / N * Math.PI * 2 - Math.PI / 2 + rot;
        let len = 2.5 + amp[bin] * rr * .32 + (Math.sin(a * 5 + t * 1.6) + 1) * 1.1;
        let al = .32 + amp[bin] * .65;
        if (busyT) { const da = Math.atan2(Math.sin(a - busyT * 4.2), Math.cos(a - busyT * 4.2)); const on = Math.exp(-da * da * 6); len += on * 7; al += on * .6; }
        g.globalAlpha = Math.min(.95, al);
        const ca = Math.cos(a), sa = Math.sin(a), r0 = rr + 4;
        g.beginPath(); g.moveTo(cx + ca * r0, cy + sa * r0); g.lineTo(cx + ca * (r0 + len), cy + sa * (r0 + len)); g.stroke();
      }
      g.globalAlpha = 1;
    };

    const loop = (now: number) => { if (seen) draw(now); raf = requestAnimationFrame(loop); };
    const ro = new ResizeObserver(fit); ro.observe(stage);
    const io = new IntersectionObserver(([e]) => { seen = e.isIntersecting; });
    io.observe(stage);
    fit();
    if (!still) raf = requestAnimationFrame(loop);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); };
  }, []);

  return <canvas ref={cv} className="spk-print" aria-hidden />;
}
