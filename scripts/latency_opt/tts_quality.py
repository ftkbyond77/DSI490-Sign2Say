"""Phase-4 latency · TTS quality gate for tts_bench.py output (local, $0: Thai Whisper medium, CTranslate2 — the reverse-speech model).

Per config: ASR-CER vs the input text (mean, and paired vs the baseline config on the same clip), final-word completeness (the reference's last
word is in the transcript), duration ratio vs baseline, and a simple artefact check (clipped samples / non-finite / near-silent).

  python scripts/latency_opt/tts_quality.py --dir cache/latency_opt/tts --whisper <folder of whisper-th-medium> [--base base]
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


def norm(s):
    return re.sub(r"[\s\.,!?\"'“”‘’…\-ๆ]", "", s or "")


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--whisper", default="/models/whisper-th-medium")
    ap.add_argument("--base", default="base")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--asr-only", action="store_true", help="only transcribe into asr.json (e.g. inside the reverse-speech image, where ctranslate2 works)")
    ap.add_argument("--cache", default="asr.json", help="transcript cache file inside --dir")
    ap.add_argument("--configs", default="", help="comma list: only these configs (default: every config in bench.json)")
    a = ap.parse_args()
    root = Path(a.dir)
    bench = json.loads((root / "bench.json").read_text(encoding="utf-8"))
    cache_f = root / a.cache
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    rows = [r for r in bench["rows"] if not a.configs or r["config"] in a.configs.split(",")]
    todo = [r for r in rows if f"{r['config']}/{r['voice']}_{r['i']:02d}.wav" not in cache]
    if todo:
        from faster_whisper import WhisperModel
        m = WhisperModel(a.whisper, device=a.device, compute_type="float16" if a.device == "cuda" else "int8")
        for n, r in enumerate(todo):
            f = root / r["config"] / f"{r['voice']}_{r['i']:02d}.wav"
            seg, _ = m.transcribe(str(f), language="th", beam_size=5, vad_filter=False, condition_on_previous_text=False)
            cache[f"{r['config']}/{f.name}"] = "".join(s.text for s in seg).strip()
            if n % 40 == 39:
                cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8"); print(n + 1, "/", len(todo), flush=True)
        cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    if a.asr_only:
        return
    import soundfile as sf
    from pythainlp.tokenize import word_tokenize
    for r in rows:
        f = root / r["config"] / f"{r['voice']}_{r['i']:02d}.wav"
        k = f"{r['config']}/{f.name}"
        y, sr = sf.read(f)
        r["asr"] = cache[k]; r["cer"] = cer(r["text"], r["asr"])
        last = [w for w in word_tokenize(r["text"], keep_whitespace=False) if norm(w)][-1]
        r["last_ok"] = norm(last) in norm(r["asr"])[-(len(norm(last)) + 4):]
        r["artefact"] = bool((not np.all(np.isfinite(y))) or np.mean(np.abs(y) >= 0.985) > 5e-4 or np.sqrt(np.mean(y ** 2)) < 3e-3)
    base = {(r["voice"], r["i"]): r for r in rows if r["config"] == a.base}
    out = {}
    for c in dict.fromkeys(r["config"] for r in rows):
        sel = [r for r in rows if r["config"] == c]
        d = [r["cer"] - base[(r["voice"], r["i"])]["cer"] for r in sel]
        bs = np.random.default_rng(0).choice(len(d), (2000, len(d)))
        lo, hi = np.percentile(np.mean(np.array(d)[bs], 1), [2.5, 97.5])
        out[c] = dict(n=len(sel), cer=float(np.mean([r["cer"] for r in sel])), d_cer=float(np.mean(d)), d_cer_ci=[float(lo), float(hi)],
                      last_word_ok=float(np.mean([r["last_ok"] for r in sel])), artefacts=int(sum(r["artefact"] for r in sel)),
                      dur_ratio=float(np.median([r["audio_s"] / base[(r["voice"], r["i"])]["audio_s"] for r in sel])),
                      total_ms_p50=float(np.median([r["total_ms"] for r in sel])), ode_ms_p50=float(np.median([r["ode_ms"] for r in sel])),
                      voc_ms_p50=float(np.median([r["vocoder_ms"] for r in sel])), rtf_p50=float(np.median([r["rtf"] for r in sel])),
                      vram_mb=float(max(r["vram_mb"] for r in sel)))
        o = out[c]
        print(f"{c:14s} total {o['total_ms_p50']:6.0f} ms  CER {o['cer']:.3f} (Δ {o['d_cer']:+.3f} [{lo:+.3f},{hi:+.3f}])  last-word {o['last_word_ok']:.2f}  "
              f"artefacts {o['artefacts']}  dur×{o['dur_ratio']:.2f}")
    (root / "quality.json").write_text(json.dumps(dict(summary=out, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
