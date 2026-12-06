"use client";
// “ออฟไลน์” banner on every page: the browser lost its network (navigator.onLine / offline event). When it comes back, a short
// “กลับมาออนไลน์แล้ว” confirms it and disappears. Nothing is shown while online (the usual case).
import { useEffect, useState } from "react";

export default function NetBanner() {
  const [state, setState] = useState<"online" | "offline" | "back">("online");
  useEffect(() => {
    let t = 0;
    const off = () => { window.clearTimeout(t); setState("offline"); };
    const on = () => { setState("back"); window.clearTimeout(t); t = window.setTimeout(() => setState("online"), 3500); };
    if (!navigator.onLine) off();
    window.addEventListener("offline", off);
    window.addEventListener("online", on);
    return () => { window.removeEventListener("offline", off); window.removeEventListener("online", on); window.clearTimeout(t); };
  }, []);
  if (state === "online") return null;
  return state === "offline"
    ? <div className="net-banner" role="alert"><span className="dot" /><b>ออฟไลน์</b>ไม่มีการเชื่อมต่ออินเทอร์เน็ต — การแปลและเสียงพูดจะใช้ไม่ได้จนกว่าจะเชื่อมต่อใหม่</div>
    : <div className="net-banner ok" role="status"><span className="dot" /><b>กลับมาออนไลน์แล้ว</b></div>;
}
