// /speak: one small portrait per OpenAI voice — its name drawn as a picture (cedar = tree rings, marin = waves, shimmer = sparkles …).
// The inner group `.vg-core` breathes with --lv (0..1, set by the carousel while that voice's demo plays).
import { useId } from "react";

type Pal = [string, string, string];      // background from → to, ink
export const GLYPH_PAL: Record<string, Pal> = {
  cedar: ["#7c4a2d", "#2f5d3a", "#f6e7c8"], alloy: ["#8fa3ad", "#3d4f5c", "#ffffff"], ash: ["#9a92a6", "#4a4458", "#f3eefa"],
  echo: ["#1e3a8a", "#0e7490", "#cffafe"], verse: ["#4338ca", "#c2410c", "#fff7ed"], marin: ["#0891b2", "#1e40af", "#e0f2fe"],
  ballad: ["#be185d", "#6b21a8", "#fce7f3"], coral: ["#fb7185", "#f97316", "#fff1f2"], sage: ["#84a98c", "#52796f", "#f1f5e9"],
  shimmer: ["#c4b5fd", "#f0abfc", "#fffbeb"],
};

function Motif({ id, ink }: { id: string; ink: string }) {
  const s = { fill: "none", stroke: ink, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  switch (id) {
    case "cedar":      // tree rings
      return <g {...s} strokeWidth={3}>
        <path d="M60 30c17 0 30 13 30 30s-14 31-31 30-29-14-29-31 13-29 30-29z" opacity={.45} />
        <path d="M60 41c11 0 20 8 20 19s-9 21-21 20-19-9-19-20 9-19 20-19z" opacity={.7} />
        <path d="M60 51c5 0 9 4 9 9s-4 10-10 9-8-4-8-9 4-9 9-9z" /><circle cx={60} cy={60} r={2} fill={ink} />
      </g>;
    case "alloy":      // a faceted gem
      return <g strokeWidth={2.4} {...s}>
        <path d="M60 28l27 16v32L60 92 33 76V44z" fill={ink} fillOpacity={.12} /><path d="M60 28v64M33 44l54 32M87 44L33 76" opacity={.6} />
        <path d="M60 44l14 8v16l-14 8-14-8V52z" fill={ink} fillOpacity={.35} />
      </g>;
    case "ash":        // soft smoke curls
      return <g {...s} strokeWidth={3.2}>
        <path d="M38 80c-8-10 2-22 12-16 6-12 24-10 24 4 10-4 18 8 8 16" opacity={.55} />
        <path d="M46 58c-4-8 4-16 11-11 3-9 17-8 17 2" /><path d="M54 40c0-5 6-8 10-4" opacity={.75} />
      </g>;
    case "echo":       // a voice and its echoes
      return <g {...s} strokeWidth={3.4}>
        <circle cx={40} cy={60} r={6} fill={ink} stroke="none" />
        <path d="M54 46a20 20 0 0 1 0 28" /><path d="M64 37a32 32 0 0 1 0 46" opacity={.7} /><path d="M74 28a44 44 0 0 1 0 64" opacity={.4} />
      </g>;
    case "verse":      // lines of a poem, each with its own rhythm
      return <g {...s} strokeWidth={3.2}>
        <path d="M30 44q8-8 15 0t15 0 15 0 15 0" /><path d="M30 60q10-12 20 0t20 0 20 0" opacity={.8} />
        <path d="M30 76q6-6 12 0t12 0 12 0 12 0 12 0" opacity={.55} />
      </g>;
    case "marin":      // sun over the sea
      return <g {...s} strokeWidth={3.2}>
        <circle cx={70} cy={44} r={10} fill={ink} fillOpacity={.85} stroke="none" />
        <path d="M28 66q8-7 16 0t16 0 16 0 16 0" /><path d="M28 78q8-7 16 0t16 0 16 0 16 0" opacity={.6} />
      </g>;
    case "ballad":     // a note that turns into a heart
      return <g {...s} strokeWidth={3}>
        <path d="M50 78V40l26-6v36" /><ellipse cx={45} cy={79} rx={7} ry={5.5} fill={ink} stroke="none" />
        <path d="M71 70c0-5 7-6 8 0 1-6 8-5 8 0 0 6-8 10-8 10s-8-4-8-10z" fill={ink} stroke="none" opacity={.8} />
      </g>;
    case "coral":      // branching coral
      return <g {...s} strokeWidth={3.6}>
        <path d="M60 92V64M60 64L46 50V36M60 64l14-16V32M46 50l-10-6M74 48l10-4M60 76l-12-6M60 72l12-8" />
        <circle cx={46} cy={34} r={3} fill={ink} stroke="none" /><circle cx={74} cy={30} r={3} fill={ink} stroke="none" />
        <circle cx={35} cy={43} r={3} fill={ink} stroke="none" /><circle cx={85} cy={43} r={3} fill={ink} stroke="none" />
      </g>;
    case "sage":       // a leaf
      return <g {...s} strokeWidth={3}>
        <path d="M36 84C34 52 56 34 86 34c0 30-18 52-50 50z" fill={ink} fillOpacity={.22} />
        <path d="M36 84L76 44M50 70l-2-12M58 62l10 1M64 56l-2-10" opacity={.85} />
      </g>;
    default:           // shimmer: sparkles
      return <g fill={ink} stroke="none">
        <path d="M58 30l5 19 19 5-19 5-5 19-5-19-19-5 19-5z" /><path d="M82 66l3 9 9 3-9 3-3 9-3-9-9-3 9-3z" opacity={.8} />
        <path d="M38 70l2 6 6 2-6 2-2 6-2-6-6-2 6-2z" opacity={.65} />
      </g>;
  }
}

export default function VoiceGlyph({ id, size = 96 }: { id: string; size?: number }) {
  const u = useId().replace(/:/g, "");
  const [a, b, ink] = GLYPH_PAL[id] ?? GLYPH_PAL.alloy;
  return (
    <svg className="vglyph" width={size} height={size} viewBox="0 0 120 120" aria-hidden>
      <defs>
        <linearGradient id={`g${u}`} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor={a} /><stop offset="1" stopColor={b} /></linearGradient>
        <radialGradient id={`h${u}`} cx=".3" cy=".25" r=".7"><stop offset="0" stopColor="#fff" stopOpacity=".45" /><stop offset="1" stopColor="#fff" stopOpacity="0" /></radialGradient>
      </defs>
      <circle cx={60} cy={60} r={58} fill={`url(#g${u})`} />
      <circle cx={60} cy={60} r={58} fill={`url(#h${u})`} />
      <g className="vg-core"><Motif id={id} ink={ink} /></g>
    </svg>
  );
}
