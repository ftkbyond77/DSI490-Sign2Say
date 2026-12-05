import type { TranslateResult } from "./api";
import { shows, shownText } from "./shown";

/** The user's word for “I” (settings → สรรพนาม): the sign ฉัน is shown and spoken as this word. Default ฉัน (no change). */
export const PRONOUNS = ["ฉัน", "ผม", "กระผม", "ดิฉัน", "หนู", "เรา"] as const;
export type Pronoun = (typeof PRONOUNS)[number];
export const DEFAULT_PRONOUN: Pronoun = "ฉัน";
export const PRONOUN_HINT: Record<Pronoun, string> = { "ฉัน": "ทั่วไป", "ผม": "ชาย", "กระผม": "ชาย · สุภาพ", "ดิฉัน": "หญิง · สุภาพ", "หนู": "หญิง · เด็ก", "เรา": "กันเอง" };
export const isPronoun = (x: unknown): x is Pronoun => typeof x === "string" && (PRONOUNS as readonly string[]).includes(x);

const SIGN_I = "ฉัน";
const PAUSE = "…";
const THAI = /[฀-๿]/;

let seg: Intl.Segmenter | null | undefined;
function segmenter() {
  if (seg === undefined) { try { seg = new Intl.Segmenter("th", { granularity: "word" }); } catch { seg = null; } }
  return seg;
}

/** One word / chunk with ฉัน as the chosen pronoun. Only the WORD ฉัน is replaced (a dictionary word split: “ของฉัน” → ของ+ผม,
 *  “ฉันทามติ” stays): a plain token is compared directly, a joined chunk goes through the browser's Thai word segmenter. */
export function mapPronoun(token: string, p: Pronoun = DEFAULT_PRONOUN) {
  if (p === SIGN_I || !token.includes(SIGN_I)) return token;
  if (token === SIGN_I) return p;
  const s = segmenter();
  if (!s) return token.replace(/ฉัน(?![฀-๿])/g, p);          // no segmenter: only a ฉัน that ends the chunk
  let out = "";
  for (const x of s.segment(token)) out += x.segment === SIGN_I ? p : x.segment;
  return out;
}

const isPause = (w: string) => w === "[?]" || /^(…|\.{2,}|_{2,})+$/.test(w);

/** Word segments → one sentence, the server composer's rule (modules/language.py rules_compose): Thai words join with no space, a
 *  spelled Latin name / number keeps spaces around it; a sign that could not be read stays a pause (“…”, neighbours = one pause). */
export function joinWords(words: string[]) {
  let out = "", prev = "";
  for (const raw of words) {
    const w = raw.trim();
    if (!w) continue;
    if (isPause(w)) { if (prev !== PAUSE) { out = out ? `${out} ${PAUSE}` : PAUSE; prev = PAUSE; } continue; }
    const glue = !out ? "" : prev === PAUSE ? " " : THAI.test(prev.slice(-1)) && THAI.test(w[0]) ? "" : " ";
    out += glue + w; prev = w;
  }
  return out.trim();
}

/** A user's edit of one result (chips: corrected word / removed segment), applied with the “ปรับ” button. Keys = index among the signs
 *  (segments without transitions — the order of the chips). */
export type WordEdit = { fix: Record<number, string>; removed: number[] };
export const emptyEdit = (): WordEdit => ({ fix: {}, removed: [] });
export const sameEdit = (a?: WordEdit | null, b?: WordEdit | null) => {
  const A = a ?? emptyEdit(), B = b ?? emptyEdit();
  const ka = Object.keys(A.fix), kb = Object.keys(B.fix);
  return ka.length === kb.length && ka.every((k) => A.fix[+k] === B.fix[+k]) && A.removed.length === B.removed.length && A.removed.every((i) => B.removed.includes(i));
};
export const isEmptyEdit = (e?: WordEdit | null) => !e || (!Object.keys(e.fix).length && !e.removed.length);

/** The word segments of a result: after the user's edit, the signs in order (corrected, removed ones left out, unread = [?]); else the words
 *  the screen shows today (shownText: the server's sentence, or the words that pass the filter). */
export function segmentWords(r: TranslateResult, minP: number, edit: WordEdit | null | undefined = r.edit): string[] {
  if (!isEmptyEdit(edit)) {
    const signs = r.segments.filter((s) => s.status !== "transition");
    return signs.flatMap((s, i) => (edit!.removed.includes(i) ? [] : [edit!.fix[i] ?? (shows(s, minP) ? s.word : "[?]")]));
  }
  return shownText(r, minP).text.split(/\s+/).filter(Boolean);
}

/** The text of a result — `words`: the segments with spaces (the top line), `sentence`: the joined sentence (“Sentence Adjusted”, and what
 *  is spoken) — both with the user's pronoun. */
export function resultText(r: TranslateResult, minP: number, p: Pronoun = DEFAULT_PRONOUN, edit?: WordEdit | null) {
  const w = segmentWords(r, minP, edit === undefined ? r.edit : edit).map((x) => mapPronoun(x, p));
  return { words: w.join(" "), sentence: joinWords(w) };
}

/** What the voice says for a result (say() and the early voice prefetch use the same text, so a prefetched clip still matches). */
export const spokenText = (r: TranslateResult, minP: number, p: Pronoun = DEFAULT_PRONOUN) => resultText(r, minP, p).sentence;
