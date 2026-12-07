import type { Metadata } from "next";
import Example from "./Example";

export const metadata: Metadata = { title: "ตัวอย่างหน้า 404 / Error — Sign2Say", robots: { index: false } };

// Preview of the 404 and error screens (the real ones only appear on a bad URL or a crash). ?kind=error opens the error variant.
export default function Page() {
  return <Example />;
}
