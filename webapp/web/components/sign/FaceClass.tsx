"use client";
// The face class of one result (the face model's reading of the face picture during the sentence): the class name, its Thai meaning and the
// confidence, plus the class during each sign when the face model has one. Display only — the words and the sentence never read it.
import { FACE_CLASS, FACE_ICON, FACE_TH, faceClass, type TranslateResult } from "@/lib/api";
import { shows } from "@/lib/shown";

const name = (c: string) => FACE_CLASS[c] ?? c;

/** minP: the word filter of the screen — a sign below it is "[?]" here too (never a guessed word). */
export default function FaceClass({ r, onTeal = false, perWord = true, minP = 0.8 }: { r: TranslateResult; onTeal?: boolean; perWord?: boolean; minP?: number }) {
  const f = faceClass(r);
  if (!f) return null;
  const words = r.segments.filter((s) => s.status !== "transition");
  const per = perWord ? f.perWord.map((x, i) => (x && words[i] ? { w: shows(words[i], minP) && words[i].word ? words[i].word : "[?]", x } : null))
    .filter(Boolean) as { w: string; x: NonNullable<typeof f.perWord[number]> }[] : [];
  return (
    <div className={`face-class ${onTeal ? "teal" : ""}`} aria-label="คลาสสีหน้า">
      <span className="fc-main" title={f.source === "model" ? "จาก Face model (ภาพใบหน้าระหว่างประโยค)" : "จากจุดใบหน้า (blendshape)"}>
        <span className="fc-ic" aria-hidden>{FACE_ICON[f.cls] ?? "🙂"}</span>
        <span className="fc-k">สีหน้า</span>
        <b>{name(f.cls)}</b>
        <span className="fc-th">{FACE_TH[f.cls] ?? f.cls}</span>
        {f.conf != null && <span className="fc-p">{Math.round(f.conf * 100)}%</span>}
        {f.near && <span className="fc-near">ใกล้เคียง {name(f.near.cls)} {Math.round(f.near.p * 100)}%</span>}
      </span>
      {per.length > 0 && (
        <span className="fc-per">
          {per.map(({ w, x }, i) => (
            <span key={i} title={x.expression === "unknown" ? "ไม่แน่ใจ" : `${FACE_TH[x.expression] ?? x.expression} ${Math.round(x.confidence * 100)}%`}>
              {w}: {name(x.expression)}
            </span>
          ))}
        </span>
      )}
    </div>
  );
}
