// The vocabulary tiers of the tutorial's second section. Static file built from the shipped model by scripts/build-vocab-tiers.py
// (no API call: the tutorial must work even when sign-api is still starting).
import { useEffect, useState } from "react";

export type DailyTier = "platinum" | "gold" | "silver";
export type BronzeLevel = "high" | "medium" | "low";
export type DailyWord = { w: string; tier: DailyTier; acc: number; signers: number; clips: number };
/** acc: top-1 accuracy over the whole bank; method "loso" = leave-one-signer-out, "loco" = leave-one-clip-out by the same signer
 *  (1-signer words, an optimistic bound); null = cannot be measured (one clip) */
export type BronzeWord = { w: string; level: BronzeLevel; signers: number; clips: number; acc: number | null; method: "loso" | "loco" | null };
export type LevelSummary = { words: number; measured: number; method: "loso" | "loco"; acc: number | null; signers: number; clips: number };
export type VocabTiers = { model: string; daily: DailyWord[]; bronze: BronzeWord[]; bronzeSummary: Record<BronzeLevel, LevelSummary> };

type Raw = {
  model: string; daily: [string, DailyTier, number, number, number][];
  bronze: [string, BronzeLevel, number, number, number | null, "loso" | "loco" | null][]; bronze_summary: Record<BronzeLevel, LevelSummary>;
};

let cache: Promise<VocabTiers> | null = null;

export function loadVocabTiers(): Promise<VocabTiers> {
  cache ??= fetch("/data/vocab-tiers.json")
    .then((r) => { if (!r.ok) throw new Error(`vocab-tiers ${r.status}`); return r.json() as Promise<Raw>; })
    .then((d) => ({
      model: d.model,
      daily: d.daily.map(([w, tier, acc, signers, clips]) => ({ w, tier, acc, signers, clips })),
      bronze: d.bronze.map(([w, level, signers, clips, acc, method]) => ({ w, level, signers, clips, acc, method })),
      bronzeSummary: d.bronze_summary,
    }))
    .catch((e) => { cache = null; throw e; });   // a failed load can be retried next time
  return cache;
}

export function useVocabTiers(enabled: boolean) {
  const [data, setData] = useState<VocabTiers | null>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!enabled || data) return;
    let live = true;
    setError(false);
    loadVocabTiers().then((d) => live && setData(d)).catch(() => live && setError(true));
    return () => { live = false; };
  }, [enabled, data, attempt]);
  return { data, error, retry: () => setAttempt((n) => n + 1) };
}

export const fmt = (n: number) => n.toLocaleString("en-US");
