"use client";
// A page crashed while rendering (MediaPipe, WebGL, the avatar …): a Thai screen with “ลองใหม่” (re-render) and “กลับหน้าแรก”, never Next's English page.
import { useEffect } from "react";
import StatusScreen from "@/components/status/StatusScreen";

export default function Error({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  useEffect(() => { console.error("[Sign2Say] page error:", error); }, [error]);
  return <StatusScreen kind="error" error={error} onRetry={reset} />;
}
