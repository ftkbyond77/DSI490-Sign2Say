// Thai, user-facing messages for the errors a screen can meet (server down / starting, no network, a bad answer).
// The raw text stays in the console for debugging; the person sees what happened and what to do next.

/** An HTTP answer that was not ok → one Thai sentence. `body` = the response text (the gateway answers 503 {"detail":"starting"}). */
export function httpMessage(status: number, body = ""): string {
  let detail = "";
  try { detail = String(JSON.parse(body)?.detail ?? ""); } catch { detail = body.slice(0, 160); }
  if (status === 503 && (detail === "starting" || !detail)) return "เซิร์ฟเวอร์กำลังเริ่มทำงาน — รอสักครู่แล้วกด “ลองใหม่”";
  if (status === 502 || status === 503 || status === 504) return "เซิร์ฟเวอร์ยังไม่พร้อมหรือไม่ตอบสนอง — รอสักครู่แล้วลองใหม่";
  if (status === 413) return "ข้อมูลใหญ่เกินไป — ลองใช้คลิปหรือประโยคที่สั้นลง";
  if (status === 429) return "มีคำขอมากเกินไป — รอสักครู่แล้วลองใหม่";
  if (status >= 500) return `เซิร์ฟเวอร์ทำงานผิดพลาด (${status}) — ลองใหม่อีกครั้ง`;
  if (status === 404) return "ไม่พบบริการที่ต้องการบนเซิร์ฟเวอร์ (404)";
  return detail ? `คำขอไม่ถูกต้อง (${status}): ${detail}` : `คำขอไม่ถูกต้อง (${status})`;
}

/** Any caught error → a Thai message (network failures and raw "503 {…}" texts included). */
export function friendlyError(e: unknown): string {
  const err = e as Error | undefined;
  const msg = err?.message ?? String(e ?? "");
  if (err?.name === "AbortError") return "ยกเลิกแล้ว";
  if (typeof navigator !== "undefined" && navigator.onLine === false) return "ไม่มีการเชื่อมต่ออินเทอร์เน็ต — ตรวจการเชื่อมต่อแล้วลองใหม่";
  if (err instanceof TypeError && /fetch|network|load failed/i.test(msg)) return "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ — ตรวจการเชื่อมต่อ แล้วลองใหม่";
  const m = /^(\d{3})\s*(.*)$/s.exec(msg);
  if (m) return httpMessage(Number(m[1]), m[2]);
  if (msg === "starting") return httpMessage(503, "");
  return msg || "เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ";
}
