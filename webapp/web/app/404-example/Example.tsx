"use client";
import { useEffect, useState } from "react";
import StatusScreen, { type StatusKind } from "@/components/status/StatusScreen";
import "./example.css";

const SAMPLE = Object.assign(new Error("WebGL context lost (ตัวอย่างข้อความ error)"), { digest: "example-1234" });

export default function Example() {
  const [kind, setKind] = useState<StatusKind>("404");
  const [n, setN] = useState(0);        // “ลองใหม่” in the preview re-mounts the screen instead of reloading the page
  useEffect(() => { if (new URLSearchParams(location.search).get("kind") === "error") setKind("error"); }, []);
  const pick = (k: StatusKind) => { setKind(k); history.replaceState(null, "", k === "error" ? "?kind=error" : location.pathname); };
  return (
    <>
      <div className="ex-switch" role="radiogroup" aria-label="เลือกหน้าตัวอย่าง">
        <span>ตัวอย่าง</span>
        {(["404", "error"] as const).map((k) => (
          <button key={k} role="radio" aria-checked={kind === k} className={kind === k ? "on" : ""} onClick={() => pick(k)}>{k === "404" ? "404" : "Error"}</button>
        ))}
      </div>
      <StatusScreen key={`${kind}-${n}`} kind={kind} path="/หน้านี้ไม่มีอยู่จริง" error={kind === "error" ? SAMPLE : null} onRetry={() => setN((x) => x + 1)} />
    </>
  );
}
