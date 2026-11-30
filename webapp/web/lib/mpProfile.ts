// MediaPipe hardware profile (phase 4 · latency opt2): which Holistic set-up works on THIS browser + GPU, remembered across visits.
//
// Before: the set-up that worked was remembered for 30 minutes only, so after any 30-minute break the page tried the full-GPU set-up again —
// on the test laptop (RTX 2050, Chrome) that set-up fails ("CalculatorGraph::Run() failed") after ~10.2 s, then GPU+CPU works
// (result_reporting/end-to-end-time2.pdf §4: MediaPipe ready 15.6 s on a first visit vs 1.5-2.6 s with the set-up remembered).
// Now a WORKING set-up (GPU or GPU+CPU) is kept for good, for the same browser version + graphics adapter + pipeline version. A new
// browser / driver / pipeline version starts a fresh test; a CPU-only result (often a transient GPU problem) still expires after 30 minutes,
// as before. Reset by hand: open any camera page with ?mpreset=1, or run thaislmResetHardware() in the console.
// The hand / face extraction itself is not touched: only which delegate set-up is tried first.

const KEY = "thaislm.mp.profile";
const OLD_KEYS = ["thaislm.mp.setup", "thaislm.mp.setup.at"];       // phase-3 keys (30-minute memory)
const PIPELINE = "holistic-1.0.1/worker-5";                         // bump when the model / worker / set-up ladder changes
const CPU_TTL_MS = 30 * 60 * 1000;

let fp: string | null = null;
/** browser + version, graphics adapter (WebGL renderer), pipeline version → one string; computed once per page. */
export function hardwareKey(): string {
  if (fp) return fp;
  let gpu = "?";
  try {
    const gl = document.createElement("canvas").getContext("webgl");
    if (gl) {
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      gpu = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    }
  } catch { /* no WebGL */ }
  const ua = navigator.userAgent.match(/(Chrome|Firefox|Edg|Version)\/(\d+)/g)?.join(" ") ?? navigator.userAgent.slice(0, 80);
  fp = `${PIPELINE}|${ua}|${navigator.platform}|${gpu}`;
  return fp;
}

type Profile = { key: string; setup: string; at: number };

export function resetHardwareProfile() {
  try { localStorage.removeItem(KEY); OLD_KEYS.forEach((k) => localStorage.removeItem(k)); } catch { /* storage blocked */ }
}

/** The set-up that worked here before ("GPU" | "GPU+CPU" | "CPU"), or null → test the ladder from the top. */
export function rememberedSetup(): string | null {
  try {
    if (typeof location !== "undefined" && new URLSearchParams(location.search).has("mpreset")) { resetHardwareProfile(); return null; }
    const p = JSON.parse(localStorage.getItem(KEY) || "null") as Profile | null;
    if (!p || p.key !== hardwareKey()) return null;
    if (p.setup === "CPU" && Date.now() - p.at > CPU_TTL_MS) { localStorage.removeItem(KEY); return null; }
    return p.setup;
  } catch { return null; }
}

export function rememberSetup(setup: string | null) {
  try {
    OLD_KEYS.forEach((k) => localStorage.removeItem(k));
    if (setup) localStorage.setItem(KEY, JSON.stringify({ key: hardwareKey(), setup, at: Date.now() } satisfies Profile));
    else localStorage.removeItem(KEY);
  } catch { /* storage blocked */ }
}

if (typeof window !== "undefined") (window as unknown as { thaislmResetHardware: () => void }).thaislmResetHardware = resetHardwareProfile;
