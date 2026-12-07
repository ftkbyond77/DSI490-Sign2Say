import type { Metadata } from "next";
import StatusScreen from "@/components/status/StatusScreen";

export const metadata: Metadata = { title: "ไม่พบหน้า — Sign2Say", robots: { index: false } };

// every unknown URL (and notFound() calls) → the Thai 404 page
export default function NotFound() {
  return <StatusScreen kind="404" />;
}
