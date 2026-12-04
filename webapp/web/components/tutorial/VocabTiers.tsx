"use client";
// Tutorial section 2 — the words the model can read, as four class cards (Platinum · Gold · Silver = the 328 daily words by how sure
// the model is; Bronze = every other word of the bank, split into high / medium / low). Numbers come from the shipped model
// (public/data/vocab-tiers.json): accuracy = leave-one-signer-out top-1 inside the bank, depth = distinct signers.
import { AnimatePresence, motion, useMotionValue, useReducedMotion, useSpring } from "motion/react";
import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { fmt, useVocabTiers, type BronzeLevel, type DailyTier, type VocabTiers as Data } from "@/lib/vocabTiers";

export type TierId = DailyTier | "bronze";

type Meta = { id: TierId; name: string; th: string; desc: string; rule: string };
const TIERS: Meta[] = [
  { id: "platinum", name: "Platinum", th: "มั่นใจสูงสุด",
    desc: "คำหลักที่โมเดลมั่นใจที่สุด มีตัวอย่างจากผู้ทำท่าหลายคนในชุดฝึก และเมื่อทดสอบกับคนที่โมเดลไม่เคยเห็น ยังจำได้สูง",
    rule: "ผู้ทำท่าในข้อมูลฝึกอย่างน้อย 4 คน และแม่นยำอย่างน้อย 90%" },
  { id: "gold", name: "Gold", th: "มั่นใจรองลงมา",
    desc: "คำหลักที่โมเดลยังมั่นใจ แต่น้อยกว่า Platinum — ตัวอย่างหรือความแม่นยำน้อยกว่าเล็กน้อย",
    rule: "ผู้ทำท่าอย่างน้อย 2 คน และแม่นยำอย่างน้อย 85%" },
  { id: "silver", name: "Silver", th: "พอมั่นใจ",
    desc: "คำที่ยังพอมั่นใจ แต่ข้อมูลยังไม่มากเท่า Platinum บางคำมีผู้ทำท่าเพียงคนเดียว ทำท่าให้ชัดและช้าลงเล็กน้อยจะช่วยได้",
    rule: "คำประจำวันที่เหลือ" },
  { id: "bronze", name: "Bronze", th: "คำนอกชุดประจำวัน",
    desc: "คำอื่นทั้งหมดที่โมเดลรู้จัก นอกเหนือจาก 328 คำในชีวิตประจำวัน ใช้ได้เมื่อเลือกคลังคำ “ทั้งหมด” ในแถบด้านบน แบ่งตามปริมาณข้อมูลเป็น 3 ระดับ",
    rule: "สูง: ผู้ทำท่า 3 คนขึ้นไป · กลาง: 2 คน · ต่ำ: 1 คน" },
];
const LEVELS: { id: BronzeLevel; th: string }[] = [{ id: "high", th: "มั่นใจสูง" }, { id: "medium", th: "ปานกลาง" }, { id: "low", th: "ไม่ค่อยมั่นใจ" }];

// the colour of each class in the word field and the legend (metal tones; bronze levels from deep to pale)
const SWATCH: Record<string, string> = {
  platinum: "#4f7391", gold: "#d29b1f", silver: "#9aa5b1", high: "#7f3f12", medium: "#b8743f", low: "#e2b48c",
};
const CAT_TH: Record<string, string> = {
  platinum: "Platinum", gold: "Gold", silver: "Silver", high: "Bronze · มั่นใจสูง", medium: "Bronze · ปานกลาง", low: "Bronze · ไม่ค่อยมั่นใจ",
};
const CATS = ["platinum", "gold", "silver", "high", "medium", "low"] as const;
type Cat = (typeof CATS)[number];

export default function VocabTiers() {
  const { data, error, retry } = useVocabTiers(true);
  const [tier, setTier] = useState<TierId>("platinum");
  if (error) return (
    <div className="vt-empty" role="alert">
      <p>โหลดคลังคำไม่สำเร็จ ตรวจการเชื่อมต่อแล้วลองอีกครั้ง</p>
      <button className="btn sm secondary" onClick={retry}>ลองอีกครั้ง</button>
    </div>
  );
  if (!data) return <div className="vt-empty"><span className="tut-spinner" aria-hidden />กำลังโหลดคลังคำ…</div>;
  return <Loaded data={data} tier={tier} setTier={setTier} />;
}

function Loaded({ data, tier, setTier }: { data: Data; tier: TierId; setTier: (t: TierId) => void }) {
  const counts = useMemo(() => {
    const c: Record<string, number> = { platinum: 0, gold: 0, silver: 0, high: 0, medium: 0, low: 0 };
    data.daily.forEach((w) => c[w.tier]++);
    data.bronze.forEach((w) => c[w.level]++);
    return c;
  }, [data]);
  const total = data.daily.length;

  return (
    <div className="vt">
      <div className="vt-head">
        <p className="vt-lead">
          ระบบอ่านคำในชีวิตประจำวันได้ <b>{fmt(total)} คำ</b> แบ่งตามความมั่นใจของโมเดลเป็น 3 class
          และรู้จักคำอื่นอีก <b>{fmt(data.bronze.length)} คำ</b> เลือกการ์ดเพื่อดูคำในแต่ละ class
        </p>
        <div className="vt-cover" aria-label={`คำประจำวัน ${total} คำ: Platinum ${counts.platinum}, Gold ${counts.gold}, Silver ${counts.silver}`}>
          {(["platinum", "gold", "silver"] as const).map((t, i) => (
            <motion.span key={t} className={`seg ${tier === t ? "on" : ""}`} style={{ background: SWATCH[t] }}
              initial={{ width: "0%" }} animate={{ width: `${((100 * counts[t]) / total).toFixed(2)}%` }} transition={{ duration: .8, delay: .15 + i * .08, ease: [.22, 1, .36, 1] }} />
          ))}
        </div>
      </div>

      <div className="vt-cards" role="tablist" aria-label="class ของคำศัพท์">
        {TIERS.map((t) => (
          <TierCard key={t.id} t={t} on={tier === t.id} onPick={() => setTier(t.id)}
            count={t.id === "bronze" ? data.bronze.length : counts[t.id]}
            acc={t.id === "bronze" ? null : meanAcc(data, t.id)} counts={counts} />
        ))}
      </div>

      <AnimatePresence mode="wait" initial={false}>
        <motion.div key={tier} className="vt-detail" role="tabpanel" id={`vt-panel-${tier}`} aria-labelledby={`vt-tab-${tier}`}
          initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: .22, ease: [.22, 1, .36, 1] }}>
          {tier === "bronze" ? <BronzeDetail data={data} counts={counts} /> : <DailyDetail data={data} tier={tier} />}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

/** mean leave-one-signer-out accuracy over the words that can be measured (>= 2 signers; one signer cannot be held out) */
function meanAcc(d: Data, tier: DailyTier) {
  const xs = d.daily.filter((w) => w.tier === tier && w.signers >= 2);
  return xs.length ? xs.reduce((s, w) => s + w.acc, 0) / xs.length : null;
}

function TierCard({ t, on, onPick, count, acc, counts }: { t: Meta; on: boolean; onPick: () => void; count: number; acc: number | null; counts: Record<string, number> }) {
  const reduce = useReducedMotion();
  const ref = useRef<HTMLButtonElement>(null);
  const rx = useMotionValue(0), ry = useMotionValue(0);
  const srx = useSpring(rx, { stiffness: 220, damping: 20 }), sry = useSpring(ry, { stiffness: 220, damping: 20 });
  const move = (e: React.PointerEvent) => {
    const el = ref.current;
    if (!el || reduce || e.pointerType === "touch") return;
    const r = el.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    rx.set((0.5 - y) * 14); ry.set((x - 0.5) * 16);
    el.style.setProperty("--mx", `${x * 100}%`); el.style.setProperty("--my", `${y * 100}%`);
  };
  const leave = () => { rx.set(0); ry.set(0); ref.current?.style.setProperty("--mx", "50%"); ref.current?.style.setProperty("--my", "0%"); };
  const bronzeTotal = counts.high + counts.medium + counts.low || 1;
  return (
    <motion.button ref={ref} type="button" role="tab" id={`vt-tab-${t.id}`} aria-selected={on} aria-controls={`vt-panel-${t.id}`}
      className={`vt-card ${t.id} ${on ? "on" : ""}`} onClick={onPick} onPointerMove={move} onPointerLeave={leave}
      style={{ rotateX: srx, rotateY: sry, transformPerspective: 900 }}
      animate={{ y: on ? -8 : 0, scale: on ? 1.02 : 1 }} whileTap={{ scale: .97 }} transition={{ type: "spring", stiffness: 320, damping: 24 }}>
      <span className="sheen" aria-hidden />
      <span className="grain" aria-hidden />
      <span className="top"><span className="name">{t.name}</span><span className="cls">Class</span></span>
      <span className="count"><b>{fmt(count)}</b> คำ</span>
      <span className="th">{t.th}</span>
      {t.id === "bronze" ? (
        <span className="levels" aria-hidden>
          {LEVELS.map((l) => <span key={l.id} style={{ flexGrow: counts[l.id] / bronzeTotal, background: SWATCH[l.id] }} />)}
        </span>
      ) : (
        <span className="acc">{acc != null ? `แม่นยำเฉลี่ย ${Math.round(acc * 100)}%` : "ยังวัดความแม่นยำไม่ได้"}</span>
      )}
    </motion.button>
  );
}

function DailyDetail({ data, tier }: { data: Data; tier: DailyTier }) {
  const meta = TIERS.find((t) => t.id === tier)!;
  const [q, setQ] = useState("");
  const words = useMemo(() => data.daily.filter((w) => w.tier === tier), [data, tier]);
  const shown = useMemo(() => (q.trim() ? words.filter((w) => w.w.includes(q.trim())) : words), [words, q]);
  const measured = words.filter((w) => w.signers >= 2);
  const acc = measured.length ? measured.reduce((s, w) => s + w.acc, 0) / measured.length : null;
  const signers = words.reduce((s, w) => s + w.signers, 0) / Math.max(1, words.length);
  return (
    <div className="vt-grid">
      <div className="vt-about">
        <h3><span className="sw" style={{ background: SWATCH[tier] }} />{meta.name} Class</h3>
        <p>{meta.desc}</p>
        <dl className="vt-stats">
          <div><dt>จำนวนคำ</dt><dd>{fmt(words.length)}</dd></div>
          <div><dt>แม่นยำเฉลี่ย</dt><dd>{acc != null ? `${Math.round(acc * 100)}%` : "—"}</dd></div>
          <div><dt>ผู้ทำท่าเฉลี่ย</dt><dd>{signers.toFixed(1)} คน</dd></div>
        </dl>
        <p className="vt-rule">เกณฑ์: {meta.rule}</p>
        <p className="vt-note">ความแม่นยำวัดโดยให้โมเดลอ่านท่าของคนที่ไม่ได้อยู่ในข้อมูลฝึกของคำนั้น คำที่มีผู้ทำท่าคนเดียวจึงยังวัดไม่ได้</p>
      </div>
      <div className="vt-words">
        <input className="vt-search" value={q} onChange={(e) => setQ(e.target.value)} placeholder={`ค้นหาใน ${meta.name}…`} aria-label={`ค้นหาคำใน ${meta.name}`} />
        <ul className="vt-chips" aria-label={`คำใน ${meta.name}`}>
          {shown.map((w) => (
            <li key={w.w} className={`vt-chip ${tier}`} title={w.signers >= 2 ? `แม่นยำ ${Math.round(w.acc * 100)}% · ผู้ทำท่า ${w.signers} คน` : "ผู้ทำท่า 1 คน · ยังวัดความแม่นยำไม่ได้"}>
              <span>{w.w}</span>
              {w.signers >= 2 ? <i style={{ ["--a" as string]: w.acc }} aria-hidden /> : <i className="na" aria-hidden />}
            </li>
          ))}
          {shown.length === 0 && <li className="vt-none">ไม่พบคำนี้ใน {meta.name} ลองดูการ์ดอื่น</li>}
        </ul>
      </div>
    </div>
  );
}

function BronzeDetail({ data, counts }: { data: Data; counts: Record<string, number> }) {
  const [level, setLevel] = useState<BronzeLevel | "all">("all");
  const [q, setQ] = useState("");
  const dq = useDeferredValue(q.trim());
  const [limit, setLimit] = useState(160);
  useEffect(() => setLimit(160), [level, dq]);
  const list = useMemo(() => data.bronze.filter((w) => (level === "all" || w.level === level) && (!dq || w.w.includes(dq))), [data, level, dq]);
  const focus = useMemo<Set<Cat>>(() => new Set(level === "all" ? ["high", "medium", "low"] : [level]), [level]);
  return (
    <div className="vt-bronze">
      <div className="vt-about">
        <h3><span className="sw" style={{ background: SWATCH.medium }} />Bronze Class</h3>
        <p>{TIERS[3].desc}</p>
        <div className="vt-levels" role="radiogroup" aria-label="ระดับความมั่นใจ">
          <button role="radio" aria-checked={level === "all"} className={`vt-all ${level === "all" ? "on" : ""}`} onClick={() => setLevel("all")}>
            ทั้งหมด<small>{fmt(data.bronze.length)} คำ</small>
          </button>
          {LEVELS.map((l) => {
            const S = data.bronzeSummary[l.id], est = S.method === "loco";
            return (
              <button key={l.id} role="radio" aria-checked={level === l.id} className={`vt-level ${level === l.id ? "on" : ""}`}
                style={{ ["--c" as string]: SWATCH[l.id] }} onClick={() => setLevel(l.id)}>
                <span className="vt-lv-head"><span className="sw" />{l.th}<small>{fmt(S.words)} คำ</small></span>
                <span className="vt-metric">
                  <span className="k">แม่นยำเฉลี่ย</span>
                  <span className="bar" aria-hidden><i style={{ width: `${Math.round((S.acc ?? 0) * 100)}%` }} /></span>
                  <b>{S.acc == null ? "—" : `${est ? "≈" : ""}${Math.round(S.acc * 100)}%`}</b>
                </span>
                <span className="vt-metric">
                  <span className="k">ผู้ทำท่าเฉลี่ย</span>
                  <span className="dots" aria-hidden>{Array.from({ length: 7 }, (_, i) => <i key={i} className={i < Math.round(S.signers) ? "on" : ""} />)}</span>
                  <b>{S.signers.toFixed(1)} คน</b>
                </span>
                {est && <span className="vt-lv-note">ประมาณจาก {fmt(S.measured)} คำที่มีมากกว่า 1 คลิป (ทดสอบกับคนเดิม จึงสูงกว่าใช้งานจริง)</span>}
              </button>
            );
          })}
        </div>
        <p className="vt-rule">เกณฑ์: {TIERS[3].rule}</p>
        <p className="vt-note">ความแม่นยำของ Bronze วัดโดยให้คำนั้นแข่งกับคำทั้งคลัง (~9.6k คำ) และอ่านท่าของคนที่ไม่ได้อยู่ในข้อมูลของคำนั้น จึงต่ำกว่าคำประจำวันที่แข่งกันเพียง 328 คำ</p>
      </div>
      <WordField data={data} focus={focus} />
      <div className="vt-words wide">
        <input className="vt-search" value={q} onChange={(e) => setQ(e.target.value)} placeholder={`ค้นหาใน ${fmt(data.bronze.length)} คำ…`} aria-label="ค้นหาคำใน Bronze" />
        <p className="vt-count" aria-live="polite">{dq || level !== "all" ? `พบ ${fmt(list.length)} คำ` : `${fmt(list.length)} คำ เรียงจากข้อมูลมากไปน้อย`}</p>
        <ul className="vt-chips">
          {list.slice(0, limit).map((w) => (
            <li key={w.w} className={`vt-chip b-${w.level}`} title={`${CAT_TH[w.level]} · ผู้ทำท่า ${w.signers} คน · ${w.clips} คลิป${w.acc == null ? "" : ` · แม่นยำ ${w.method === "loco" ? "≈" : ""}${Math.round(w.acc * 100)}%`}`}><span>{w.w}</span></li>
          ))}
          {list.length === 0 && <li className="vt-none">ไม่พบคำนี้ ลองค้นด้วยคำที่สั้นลง</li>}
        </ul>
        {list.length > limit && <button className="btn sm secondary vt-more" onClick={() => setLimit((n) => n + 400)}>แสดงเพิ่ม ({fmt(list.length - limit)} คำ)</button>}
      </div>
    </div>
  );
}

/** Every word the model knows as one cell, coloured by its class; the chosen classes are bright, the rest fade. Canvas: ~9.5k cells. */
function WordField({ data, focus }: { data: Data; focus: Set<Cat> }) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const reduce = useReducedMotion();
  const [width, setWidth] = useState(0);
  const [tip, setTip] = useState<{ x: number; y: number; w: string; c: Cat } | null>(null);
  const cells = useMemo(() => {
    const out: { w: string; c: Cat }[] = [];
    for (const t of ["platinum", "gold", "silver"] as const) data.daily.forEach((d) => d.tier === t && out.push({ w: d.w, c: t }));
    for (const l of ["high", "medium", "low"] as const) data.bronze.forEach((d) => d.level === l && out.push({ w: d.w, c: l }));
    return out;
  }, [data]);
  const layout = useMemo(() => {
    if (!width) return null;
    const n = cells.length, targetH = width < 520 ? 200 : 168;
    const cols = Math.ceil(Math.sqrt((n * width) / targetH));
    const s = width / cols, rows = Math.ceil(n / cols);
    return { cols, s, rows, h: Math.ceil(rows * s) };
  }, [width, cells.length]);
  const drawn = useRef(0);                 // how many cells the entrance sweep has drawn (the sweep runs once)

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !layout) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.round(width * dpr); cv.height = Math.round(layout.h * dpr);
    cv.style.height = `${layout.h}px`;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const { cols, s } = layout, gap = s > 4 ? 1 : 0.6;
    const paint = (upto: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, layout.h);
      for (let i = 0; i < upto; i++) {
        const c = cells[i].c;
        ctx.globalAlpha = focus.has(c) ? 1 : 0.2;
        ctx.fillStyle = SWATCH[c];
        ctx.fillRect((i % cols) * s, Math.floor(i / cols) * s, s - gap, s - gap);
      }
      ctx.globalAlpha = 1;
    };
    if (reduce || drawn.current >= cells.length) { drawn.current = cells.length; paint(cells.length); return; }
    let raf = 0;
    const t0 = performance.now(), dur = 900;
    const step = (t: number) => {
      const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
      drawn.current = Math.round(e * cells.length);
      paint(drawn.current);
      if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [layout, width, cells, focus, reduce]);

  const hover = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!layout) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const i = Math.floor(y / layout.s) * layout.cols + Math.floor(x / layout.s);
    if (i < 0 || i >= cells.length || x < 0 || x >= width) { setTip(null); return; }
    setTip({ x: Math.min(Math.max(x, 70), width - 70), y, w: cells[i].w, c: cells[i].c });
  };

  return (
    <figure className="vt-field">
      <div ref={wrap} className="vt-canvas">
        <canvas ref={canvas} onPointerMove={hover} onPointerDown={hover} onPointerLeave={() => setTip(null)}
          role="img" aria-label={`คำทั้งหมด ${fmt(cells.length)} คำ แต่ละช่องคือหนึ่งคำ สีบอก class`} />
        {tip && <div className="vt-tip" style={{ left: tip.x, top: tip.y }}><b>{tip.w}</b><span>{CAT_TH[tip.c]}</span></div>}
      </div>
      <figcaption className="vt-legend">
        {CATS.map((c) => <span key={c} className={focus.has(c) ? "" : "dim"}><i style={{ background: SWATCH[c] }} />{CAT_TH[c]}</span>)}
        <em>หนึ่งช่อง = หนึ่งคำ · ชี้หรือแตะเพื่อดูคำ</em>
      </figcaption>
    </figure>
  );
}
