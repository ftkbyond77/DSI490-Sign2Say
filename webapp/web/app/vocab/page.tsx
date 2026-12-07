"use client";
// คลังคำ — the words the sign model can read (conversation vocabulary). Tap a word: a popup with the avatar signing it, right here
// (WordSignPopup). The chip is still a link to /text?q=… so Ctrl/middle-click or "open in new tab" opens the full page as before.
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import AppShell from "@/components/AppShell";
import WordSignPopup from "@/components/vocab/WordSignPopup";
import { vocabList } from "@/lib/api";
import { friendlyError } from "@/lib/errors";
import { ErrorNote } from "@/components/ui";

const KEEP_WARM_MS = 90_000;   // after closing, keep the 3D character loaded this long so the next word opens instantly

export default function Vocab() {
  const [words, setWords] = useState<string[] | null>(null);
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);
  const [mounted, setMounted] = useState(false);
  const warm = useRef(0);
  const lastChip = useRef<HTMLElement | null>(null);
  const [loadErr, setLoadErr] = useState("");
  const load = useCallback(() => {
    setLoadErr(""); setWords(null);
    vocabList().then((v) => setWords(v.filter((w) => !/^[A-Z]$/.test(w)))).catch((e) => { setWords([]); setLoadErr(friendlyError(e)); });
  }, []);
  useEffect(() => { load(); }, [load]);
  const shown = useMemo(() => (words ?? []).filter((w) => !q.trim() || w.includes(q.trim())).sort((a, b) => a.localeCompare(b, "th")), [words, q]);
  const list = shown.slice(0, 600);

  const show = useCallback((w: string) => {
    window.clearTimeout(warm.current);
    setMounted(true); setOpen(w); setNonce((n) => n + 1);
  }, []);
  const close = useCallback(() => {
    setOpen(null);
    window.clearTimeout(warm.current);
    warm.current = window.setTimeout(() => setMounted(false), KEEP_WARM_MS);
    lastChip.current?.focus({ preventScroll: true });
  }, []);
  useEffect(() => () => window.clearTimeout(warm.current), []);

  const i = open ? list.indexOf(open) : -1;
  const step = (d: number) => {
    const w = list[i + d];
    if (!w) return;
    show(w);
    const el = document.querySelector<HTMLElement>(`.word-grid a[data-w="${CSS.escape(w)}"]`);
    if (el) { lastChip.current = el; el.scrollIntoView({ block: "nearest" }); }
  };

  return (
    <AppShell>
      <div className="title-row rise"><div><div className="hello">คำที่ระบบอ่านจากภาษามือได้</div><h1>คลังคำ</h1></div></div>
      <section className="panel">
        <input className="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="ค้นหาคำ…" aria-label="ค้นหาคำ" />
        <p className="muted">{words === null ? "กำลังโหลด…" : `${shown.length} จาก ${words.length} คำ · แตะคำเพื่อดูอวาตาร์ทำท่า`} · สะกดนิ้วได้ทั้ง A–Z และ ก–ฮ</p>
        {words && words.length === 0 && (loadErr ? <ErrorNote prefix="โหลดคลังคำไม่ได้: " msg={loadErr} onRetry={load} /> : <div className="empty-state">ไม่มีคำในคลัง</div>)}
        <div className="word-grid">
          {list.map((w) => (
            <Link key={w} href={`/text?q=${encodeURIComponent(w)}`} data-w={w} className={open === w ? "on" : undefined} aria-haspopup="dialog"
              onClick={(e) => {
                if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button !== 0) return;   // new tab / window: the full page as before
                e.preventDefault();
                lastChip.current = e.currentTarget;
                show(w);
              }}>{w}</Link>
          ))}
        </div>
      </section>
      {mounted && (
        <WordSignPopup word={open} nonce={nonce} hasPrev={i > 0} hasNext={i >= 0 && i < list.length - 1}
          onPrev={() => step(-1)} onNext={() => step(1)} onClose={close} />
      )}
    </AppShell>
  );
}
