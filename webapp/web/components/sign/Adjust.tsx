"use client";
// The user's fixes of one result card: correct a word (the chip menu), remove an extra segment (× on a chip), undo, then “ปรับคำ” applies
// them — the top line, the Sentence Adjusted row and the voice follow the applied edit. Text only: nothing is re-sent to the sign model.
import { useState } from "react";
import type { TranslateResult } from "@/lib/api";
import { emptyEdit, isEmptyEdit, resultText, sameEdit, type Pronoun, type WordEdit } from "@/lib/sentence";
import { shownText } from "@/lib/shown";
import type { ChipEdit } from "./Words";

export type Adjuster = (uid: number | undefined, edit: WordEdit | null) => void;

export function useWordEdit(r: TranslateResult, apply: Adjuster) {
  const [edit, setEdit] = useState<WordEdit>(() => r.edit ?? emptyEdit());
  const [hist, setHist] = useState<WordEdit[]>([]);
  const push = (next: WordEdit) => { setHist((h) => [...h, edit].slice(-50)); setEdit(next); };
  const chips: ChipEdit = {
    fix: edit.fix, removed: edit.removed,
    onFix: (i, word) => { if (edit.fix[i] !== word) push({ ...edit, fix: { ...edit.fix, [i]: word } }); },
    onRemove: (i) => { if (!edit.removed.includes(i)) push({ ...edit, removed: [...edit.removed, i] }); },
  };
  return {
    chips,
    dirty: !sameEdit(edit, r.edit),                       // something changed since the last ปรับคำ
    canUndo: hist.length > 0,
    undo: () => { if (!hist.length) return; setEdit(hist[hist.length - 1]); setHist((h) => h.slice(0, -1)); },
    apply: () => apply(r.uid, isEmptyEdit(edit) ? null : edit),
  };
}

/** The lines a card shows: `words` = the segments (top line), `sentence` = joined (Sentence Adjusted), `tentative` as before unless edited. */
export function cardText(r: TranslateResult, minP: number, pronoun: Pronoun) {
  const t = resultText(r, minP, pronoun);
  return { ...t, tentative: !r.edit && shownText(r, minP).tentative, edited: !!r.edit };
}

export function SentenceAdjusted({ text, onTeal = false }: { text: string; onTeal?: boolean }) {
  if (!text) return null;
  return (
    <div className={`adjusted ${onTeal ? "teal" : ""}`}>
      <span className="lbl">Sentence Adjusted</span>
      <span className="txt">{text}</span>
    </div>
  );
}

/** ปรับคำ · ย้อนกลับ — optional, quieter than ฟังเสียง. */
export function AdjustButtons({ w }: { w: ReturnType<typeof useWordEdit> }) {
  return (
    <>
      <button type="button" className={`opt-btn ${w.dirty ? "ready" : ""}`} onClick={w.apply} disabled={!w.dirty}
        title="Adjust — ใช้คำที่แก้ / ลบ กับประโยคและเสียง">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M20 6 9 17l-5-5" /></svg>
        ปรับคำ
      </button>
      <button type="button" className="opt-btn" onClick={w.undo} disabled={!w.canUndo} title="Undo — ย้อนการแก้ครั้งล่าสุด">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M9 14 4 9l5-5" /><path d="M4 9h11a5 5 0 0 1 0 10h-3" /></svg>
        ย้อนกลับ
      </button>
    </>
  );
}
