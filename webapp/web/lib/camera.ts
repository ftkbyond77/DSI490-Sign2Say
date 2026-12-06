/** Why the camera / microphone cannot be used here, before asking for it: "" = it can. Checks the secure context (http on a LAN address
 *  blocks getUserMedia in every browser), and browsers without getUserMedia (old iOS Safari, in-app browsers such as LINE / Facebook). */
export function mediaUnsupported(kind: "camera" | "mic" = "camera"): string {
  if (typeof window === "undefined") return "";
  const what = kind === "camera" ? "กล้อง" : "ไมโครโฟน";
  if (!window.isSecureContext) {
    return `เบราว์เซอร์อนุญาตให้ใช้${what}เฉพาะหน้าเว็บที่เปิดผ่าน https:// หรือ http://localhost เท่านั้น — ตอนนี้เปิดผ่าน ${location.protocol}//${location.host} `
      + "ให้เปิดด้วย https (เช่น ./start.sh --lan) หรือเปิดบนเครื่องที่รันระบบผ่าน http://localhost:8080";
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return isIOS()
      ? `เบราว์เซอร์นี้ใช้${what}ไม่ได้ — บน iPhone / iPad ให้เปิดลิงก์นี้ใน Safari (iOS 14.3 ขึ้นไป) ไม่ใช่ในแอป LINE / Facebook / Instagram`
      : `เบราว์เซอร์นี้ไม่รองรับการใช้${what} — ลองใช้ Chrome, Edge, Firefox หรือ Safari รุ่นล่าสุด`;
  }
  return "";
}

function isIOS() {
  const ua = navigator.userAgent;
  return /iPad|iPhone|iPod/.test(ua) || (ua.includes("Macintosh") && navigator.maxTouchPoints > 1);
}

/** A getUserMedia failure → what happened and how to fix it, in Thai (permission denied, no device, device busy, …). */
export function mediaErrorMessage(e: unknown, kind: "camera" | "mic" = "camera"): string {
  const pre = mediaUnsupported(kind);
  if (pre) return pre;
  const what = kind === "camera" ? "กล้อง" : "ไมโครโฟน";
  const name = (e as DOMException)?.name ?? "";
  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
    case "SecurityError":
      return `ไม่ได้รับอนุญาตให้ใช้${what} — ` + (isIOS()
        ? `บน iPhone / iPad: แตะ “aA” ในแถบที่อยู่ → การตั้งค่าเว็บไซต์ → ${what} → อนุญาต (หรือ การตั้งค่า → Safari → ${what}) แล้วโหลดหน้านี้ใหม่`
        : `คลิกไอคอนแม่กุญแจ/การตั้งค่าหน้าเว็บข้างแถบที่อยู่ → ${what} → อนุญาต แล้วโหลดหน้านี้ใหม่ (ถ้ายังไม่ได้ ให้ตรวจสิทธิ์${what}ของเบราว์เซอร์ในการตั้งค่าความเป็นส่วนตัวของระบบปฏิบัติการ)`);
    case "NotFoundError":
    case "DevicesNotFoundError":
    case "OverconstrainedError":
      return `ไม่พบ${what}บนเครื่องนี้ — ต่อ${what}แล้วลองใหม่`;
    case "NotReadableError":
    case "TrackStartError":
    case "AbortError":
      return `${what}ถูกใช้งานโดยโปรแกรมอื่นอยู่ (เช่น Zoom, Teams, LINE หรือแท็บอื่น) — ปิดโปรแกรมนั้นแล้วลองใหม่`;
    default:
      return `เปิด${what}ไม่ได้: ${(e as Error)?.message || name || "ไม่ทราบสาเหตุ"}`;
  }
}

/** Open the webcam with its widest and tallest view: the full sensor (native aspect, often 4:3), not a 16:9 crop of it.
 *  The native aspect is the one of the largest mode; a native-aspect mode shows the whole sensor at any size, so we take the smallest one
 *  from 720 lines up that runs at ≥ 24 fps (more pixels add no view, only time: MediaPipe downsamples anyway). Zoom goes to its minimum.
 *  A failure throws an Error whose message is the Thai explanation (mediaErrorMessage). */
export async function openWidestCamera(): Promise<MediaStream> {
  const why = mediaUnsupported("camera");
  if (why) throw new Error(why);
  let s: MediaStream;
  try {
    s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) { throw new Error(mediaErrorMessage(e, "camera")); }
  const tr = s.getVideoTracks()[0];
  const caps = (tr.getCapabilities?.() ?? {}) as MediaTrackCapabilities & { zoom?: { min: number } };
  const maxW = caps.width?.max, maxH = caps.height?.max;
  if (!maxW || !maxH) return s;
  const a = maxW / maxH;
  // pitty: ?cam=480 (or 360/540/…) asks for that many lines first — a lighter frame for slow machines (A/B test; default unchanged)
  const want = Number(new URLSearchParams(window.location.search).get("cam")) || 0;
  const lines = want ? [want, 720] : [720, 768, 900, 960, 1080];
  const tries = lines.filter((h) => h <= maxH).map((h) => ({ w: Math.min(maxW, Math.round((h * a) / 16) * 16), h }));
  for (const t of tries) {
    try {
      await tr.applyConstraints({ width: { exact: t.w }, height: { exact: t.h }, frameRate: { ideal: 30 }, resizeMode: "none" } as MediaTrackConstraints);
      if ((tr.getSettings().frameRate ?? 30) >= 24) break;
    } catch { /* the camera has no such mode: try the next */ }
  }
  if (caps.zoom) try { await tr.applyConstraints({ advanced: [{ zoom: caps.zoom.min } as MediaTrackConstraintSet] }); } catch { /* fixed zoom */ }
  return s;
}
