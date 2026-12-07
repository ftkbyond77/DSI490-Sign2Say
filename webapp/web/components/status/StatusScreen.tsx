"use client";
// The full-screen 404 / error page (app/not-found.tsx, app/error.tsx, app/global-error.tsx; preview: /404-example).
// Self-contained: no MediaPipe, no WebGL, no API call — it must render even when everything else is broken.
import "./status.css";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useRef } from "react";

export type StatusKind = "404" | "error";

// 21 MediaPipe hand landmarks of an open palm (viewBox 0 0 100 100) + the standard connections — the product's own "language"
const P: [number, number][] = [
  [50, 90], [37, 81], [28, 70], [22, 60], [17, 51],
  [39, 55], [37, 40], [36, 30], [35, 21],
  [50, 52], [50, 36], [50, 25], [50, 15],
  [60, 54], [62, 39], [63, 29], [64, 21],
  [69, 59], [73, 48], [76, 40], [78, 33],
];
const E: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

function HandRing({ kind }: { kind: StatusKind }) {
  return (
    <svg className="st-ring" viewBox="0 0 200 200" aria-hidden>
      <defs>
        <linearGradient id="st-g" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#b8fff4" /><stop offset=".55" stopColor="#66b2b2" /><stop offset="1" stopColor="#2dd4bf" />
        </linearGradient>
        <radialGradient id="st-core" cx=".5" cy=".5" r=".5">
          <stop offset="0" stopColor="rgba(102,178,178,.35)" /><stop offset="1" stopColor="rgba(102,178,178,0)" />
        </radialGradient>
      </defs>
      <circle cx="100" cy="100" r="96" fill="url(#st-core)" />
      <circle className="st-orbit" cx="100" cy="100" r="88" fill="none" stroke="url(#st-g)" strokeWidth="2" strokeDasharray="2 10" strokeLinecap="round" />
      <circle className="st-orbit2" cx="100" cy="100" r="74" fill="none" stroke="rgba(184,255,244,.28)" strokeWidth="1.2" strokeDasharray="60 400" strokeLinecap="round" />
      <circle cx="100" cy="100" r="62" fill="rgba(0,40,40,.55)" stroke="rgba(184,255,244,.22)" />
      <g className={`st-hand ${kind}`}><g transform="translate(47.75 42.25) scale(1.1)">
        {E.map(([a, b], i) => <line key={i} x1={P[a][0]} y1={P[a][1]} x2={P[b][0]} y2={P[b][1]} stroke="url(#st-g)" strokeWidth="2.4" strokeLinecap="round" />)}
        {P.map(([x, y], i) => <circle key={i} className="st-dot" style={{ animationDelay: `${(i % 7) * 0.18}s` }} cx={x} cy={y} r={i % 4 === 0 ? 3.4 : 2.6} />)}
      </g></g>
      {kind === "error" && <g className="st-bang"><circle cx="150" cy="56" r="16" /><path d="M150 47v11M150 64v.5" /></g>}
    </svg>
  );
}

const QUICK = [
  { href: "/sign", t: "แปลภาษามือ", d: "กล้อง → ข้อความ + เสียง" },
  { href: "/text", t: "แปลข้อความเป็นท่า", d: "พิมพ์ → อวาตาร์ทำท่า" },
  { href: "/speak", t: "อักษรเป็นเสียง", d: "พิมพ์ → เสียงพูด" },
  { href: "/vocab", t: "คลังคำ", d: "ดูท่าทุกคำที่ระบบรู้จัก" },
];

const Icon = {
  home: <svg viewBox="0 0 24 24" aria-hidden><path d="M3 11.5 12 4l9 7.5M5.5 10v9.5h5v-6h3v6h5V10" /></svg>,
  retry: <svg viewBox="0 0 24 24" aria-hidden><path d="M20 12a8 8 0 1 1-2.34-5.66M20 4v5h-5" /></svg>,
  back: <svg viewBox="0 0 24 24" aria-hidden><path d="M15 5l-7 7 7 7" /></svg>,
  arrow: <svg viewBox="0 0 24 24" aria-hidden><path d="M5 12h14M13 6l6 6-6 6" /></svg>,
};

export default function StatusScreen({ kind, onRetry, error, path: pathProp }: {
  kind: StatusKind; onRetry?: () => void; error?: (Error & { digest?: string }) | null; path?: string;
}) {
  const pathname = usePathname();
  const router = useRouter();
  const path = pathProp ?? pathname;
  const root = useRef<HTMLDivElement>(null);

  // a soft spotlight follows the pointer (one CSS variable pair; nothing re-renders)
  useEffect(() => {
    const el = root.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    const move = (e: PointerEvent) => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => { el.style.setProperty("--mx", `${e.clientX}px`); el.style.setProperty("--my", `${e.clientY}px`); });
    };
    window.addEventListener("pointermove", move, { passive: true });
    return () => { window.removeEventListener("pointermove", move); cancelAnimationFrame(raf); };
  }, []);

  const retry = onRetry ?? (() => window.location.reload());
  const is404 = kind === "404";

  return (
    <div className="st" ref={root}>
      <div className="st-bg" aria-hidden><i className="b1" /><i className="b2" /><i className="b3" /><span className="st-grid" /><span className="st-spot" /></div>

      <header className="st-top">
        <Link href="/" className="st-brand" aria-label="Sign2Say — หน้าแรก">
          <span className="st-mark"><img src="/brand/logo-128.png" width={28} height={28} alt="" /></span>Sign2Say
        </Link>
        <Link href="/privacy" className="st-toplink">ความเป็นส่วนตัว</Link>
      </header>

      <main className="st-main">
        <div className="st-chip st-in" role="status">
          <span className="st-pulse" />{is404 ? "ข้อผิดพลาด 404 · ไม่พบหน้า" : "เกิดข้อผิดพลาดในการแสดงผล"}
        </div>

        {is404
          ? <div className="st-code st-in d1" aria-label="404"><span className="st-digit">4</span><HandRing kind={kind} /><span className="st-digit">4</span></div>
          : <div className="st-code st-in d1"><HandRing kind={kind} /></div>}

        <h1 className="st-title st-in d2">{is404 ? "ไม่พบหน้าที่คุณกำลังหา" : "อ๊ะ! มีบางอย่างไม่เป็นไปตามคาด"}</h1>
        <p className="st-lead st-in d3">
          {is404
            ? <>ลิงก์อาจพิมพ์ผิด หรือหน้านี้ถูกย้ายไปแล้ว — เหมือนท่ามือที่ยังไม่มีในคลังคำของเรา</>
            : <>หน้านี้แสดงผลไม่สำเร็จ อาจเกิดจากกล้อง, WebGL ของเบราว์เซอร์ หรือการเชื่อมต่อเซิร์ฟเวอร์ ลองใหม่อีกครั้ง หรือกลับไปเริ่มที่หน้าแรก</>}
        </p>
        {is404 && path && <code className="st-path st-in d3" title={path}>{path}</code>}

        <div className="st-actions st-in d4">
          <Link href="/" className="st-btn primary">{Icon.home}กลับหน้าแรก</Link>
          <button type="button" className="st-btn ghost" onClick={retry}>{Icon.retry}ลองใหม่</button>
          {is404 && <button type="button" className="st-btn link" onClick={() => (history.length > 1 ? router.back() : router.push("/"))}>{Icon.back}ย้อนกลับ</button>}
        </div>

        {!is404 && error && (
          <details className="st-details st-in d4">
            <summary>รายละเอียดสำหรับผู้พัฒนา</summary>
            <pre>{error.message || String(error)}{error.digest ? `\n\ndigest: ${error.digest}` : ""}</pre>
          </details>
        )}

        <nav className="st-quick st-in d5" aria-label="ไปที่บริการ">
          {QUICK.map((q) => (
            <Link key={q.href} href={q.href} className="st-card">
              <span><b>{q.t}</b><small>{q.d}</small></span>{Icon.arrow}
            </Link>
          ))}
        </nav>
      </main>

      <footer className="st-foot">Sign2Say · ต้นแบบงานวิจัยแปลภาษามือไทย</footer>
    </div>
  );
}
