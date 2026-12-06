"use client";
// The root layout itself failed: this replaces it, so it brings its own <html> / <body> and styles.
import "./globals.css";
import { useEffect } from "react";
import StatusScreen from "@/components/status/StatusScreen";

export default function GlobalError({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  useEffect(() => { console.error("[Sign2Say] app error:", error); }, [error]);
  return (
    <html lang="th">
      <head><title>เกิดข้อผิดพลาด — Sign2Say</title></head>
      <body><StatusScreen kind="error" error={error} onRetry={reset} path="/" /></body>
    </html>
  );
}
