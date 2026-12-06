// The two tutorial stories (live mode, start-stop mode) acted by the signer (components/tutorial/Signer.tsx, art in
// public/tutorial/signer.svg). p = position in the loop, 0..1; everything here is a pure function of (p, ms), so any moment
// can be frozen and checked. Space = the SVG's own coordinates (shoulders at y 212, x 94 / 306). "L" is the arm on the
// viewer's left (x 94), "R" the one on the viewer's right (x 306), as the art names them.

export type Kind = "live" | "manual";
export const DURATION: Record<Kind, number> = { live: 8000, manual: 9000 };

/** wrist target (px), finger direction (deg clockwise from up), open hand 0..1, upper-arm foreshortening (1 = hanging in the picture plane) */
export type Arm = { x: number; y: number; angle: number; open: number; s: number };
/** expression weights: neutral, happy, surprised, thinking (they sum to 1) */
export type Face = { neutral: number; happy: number; surprised: number; thinking: number };
export type Pose = { L: Arm; R: Arm; face: Face; nod: number; sway: number; zoom: number };

// key poses: rest (arms down), a (both open hands meet in front of the chest), b (one hand raised beside the face, the other
// flat across the body), c (a hand at the chin, the other relaxed) -- the tutorial's own beats
type Key2 = { L: Arm; R: Arm };
const P: Record<string, Key2> = {
  rest: { L: { x: 86, y: 476, angle: 180, open: 0, s: 1 }, R: { x: 314, y: 476, angle: 180, open: 0, s: 1 } },
  a: { L: { x: 174, y: 318, angle: 28, open: 1, s: 0.62 }, R: { x: 226, y: 318, angle: -28, open: 1, s: 0.62 } },
  b: { L: { x: 176, y: 332, angle: 82, open: 1, s: 0.72 }, R: { x: 284, y: 252, angle: -6, open: 0, s: 0.55 } },
  c: { L: { x: 150, y: 362, angle: 140, open: 0, s: 0.82 }, R: { x: 238, y: 218, angle: -36, open: 0, s: 0.45 } },
};
type Key = [number, keyof typeof P];
const ARMS: Record<Kind, Key[]> = {
  live: [[0, "rest"], [0.22, "rest"], [0.28, "a"], [0.36, "b"], [0.4, "b"], [0.48, "c"], [0.52, "c"], [0.6, "a"], [0.64, "a"], [0.7, "rest"], [1, "rest"]],
  manual: [[0, "rest"], [0.16, "rest"], [0.22, "a"], [0.28, "b"], [0.31, "b"], [0.37, "c"], [0.4, "c"], [0.46, "a"], [0.52, "rest"], [1, "rest"]],
};
const SIGNING: Record<Kind, [number, number]> = { live: [0.26, 0.66], manual: [0.2, 0.48] };
const THINKING: Record<Kind, [number, number]> = { live: [0.645, 0.755], manual: [0.66, 0.775] };
const RESULT: Record<Kind, [number, number]> = { live: [0.73, 0.955], manual: [0.775, 0.955] };

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (x: number) => x * x * (3 - 2 * x);
const ease = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const ramp = (p: number, a: number, b: number) => smooth(clamp01((p - a) / (b - a)));
const window_ = (p: number, a: number, b: number, e = 0.03) => ramp(p, a, a + e) * (1 - ramp(p, b - e, b));

function seg(keys: Key[], p: number): [Key2, Key2, number] {
  for (let i = 0; i < keys.length - 1; i++) {
    const [p0] = keys[i], [p1] = keys[i + 1];
    if (p <= p1) return [P[keys[i][1]], P[keys[i + 1][1]], ease(clamp01((p - p0) / Math.max(1e-6, p1 - p0)))];
  }
  const last = P[keys[keys.length - 1][1]];
  return [last, last, 1];
}

function armAt(keys: Key[], p: number, s: "L" | "R"): Arm {
  const [a, b, t] = seg(keys, p);
  // the wrist travels on a slight arc (lifted mid-move); the hand turns and opens a beat later (follow-through)
  const arc = Math.sin(Math.PI * t) * Math.min(18, Math.hypot(a[s].x - b[s].x, a[s].y - b[s].y) * 0.12);
  const [a2, b2, t2] = seg(keys, Math.max(0, p - 0.012));
  const [a3, b3, t3] = seg(keys, Math.max(0, p - 0.02));
  return {
    x: lerp(a[s].x, b[s].x, t), y: lerp(a[s].y, b[s].y, t) - arc, s: lerp(a[s].s, b[s].s, t),
    angle: lerp(a2[s].angle, b2[s].angle, t2), open: lerp(a3[s].open, b3[s].open, t3),
  };
}

export function poseAt(kind: Kind, p: number, ms: number): Pose {
  const keys = ARMS[kind];
  const signing = window_(p, ...SIGNING[kind]);
  const thinking = window_(p, ...THINKING[kind], 0.02);
  const happy = window_(p, ...RESULT[kind], 0.03);
  // live: starts too close to the camera (surprised), then steps back (the shot zooms out)
  const surprised = kind === "live" ? 1 - ramp(p, 0.06, 0.12) + ramp(p, 0.975, 1) : 0;
  const zoom = kind === "live" ? 1 - ramp(p, 0.05, 0.14) + ramp(p, 0.97, 1) : 0;
  const th = thinking * (1 - happy) * (1 - surprised), su = surprised * (1 - happy);
  return {
    L: armAt(keys, p, "L"), R: armAt(keys, p, "R"),
    face: { neutral: Math.max(0, 1 - happy - su - th), happy, surprised: su, thinking: th },
    nod: signing * Math.sin(ms / 240),
    sway: Math.sin(ms / 1700) * 0.8 + Math.sin(ms / 610) * 0.15,
    zoom,
  };
}

export type Ui = {
  dist: "near" | "ok" | null;
  status: "wait" | "sign" | "proc" | "rec" | "done" | null;
  words: number;           // live: how many of the words have appeared under the picture
  result: boolean;
  button: "start" | "stop" | "translate" | "progress" | null;
  tight: boolean;          // brackets coral (too close)
};

export function uiAt(kind: Kind, p: number): Ui {
  if (kind === "live") return {
    dist: p < 0.09 || p > 0.985 ? "near" : p > 0.11 && p < 0.23 ? "ok" : null,
    status: p > 0.21 && p < 0.255 ? "wait" : p >= 0.255 && p < 0.645 ? "sign" : p >= 0.645 && p < 0.755 ? "proc" : null,
    words: p > 0.72 ? 0 : p >= 0.585 ? 3 : p >= 0.465 ? 2 : p >= 0.345 ? 1 : 0,
    result: p > 0.73 && p < 0.955,
    button: null,
    tight: p < 0.08 || p > 0.985,
  };
  return {
    dist: null,
    status: p >= 0.11 && p < 0.575 ? "rec" : p >= 0.575 && p < 0.77 ? "done" : null,
    words: 0,
    result: p > 0.775 && p < 0.955,
    button: p < 0.11 || p > 0.97 ? "start" : p < 0.575 ? "stop" : p < 0.66 ? "translate" : p < 0.77 ? "progress" : null,
    tight: false,
  };
}

/** manual mode: the pointer (percent of the stage) and whether it is pressing */
export function pointerAt(p: number): { x: number; y: number; press: boolean } {
  const keys: [number, [number, number]][] = [[0, [96, 112]], [0.08, [52, 89]], [0.11, [52, 89]], [0.19, [86, 98]], [0.48, [86, 98]],
    [0.55, [52, 89]], [0.66, [52, 89]], [0.74, [96, 112]], [1, [96, 112]]];
  let xy: [number, number] = keys[keys.length - 1][1];
  for (let i = 0; i < keys.length - 1; i++) {
    const [p0, a] = keys[i], [p1, b] = keys[i + 1];
    if (p <= p1) { const t = smooth(clamp01((p - p0) / Math.max(1e-6, p1 - p0))); xy = [lerp(a[0], b[0], t), lerp(a[1], b[1], t)]; break; }
  }
  const press = (p > 0.095 && p < 0.11) || (p > 0.562 && p < 0.577) || (p > 0.642 && p < 0.657);
  return { x: xy[0], y: xy[1], press };
}
