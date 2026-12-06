"""Model folders on a Docker volume instead of the Windows bind mount (phase 4 · latency opt2).

Docker Desktop on Windows serves a bind-mounted folder (./models/...) through a file-sharing layer: a sequential read runs at ~130 MB/s and
memory-mapped reads (safetensors, which the TTS checkpoint uses) are far slower — the speech model's 643 MB checkpoint took 39-54 s to load
at every `docker compose up` (result_reporting/end-to-end-time2.pdf), the sign model's files ~5 s. Read from a Docker named volume the same
file takes 0.25 s.

    local = local_copy("/app/speech-model", "/cache/models", label="speech")   # → /cache/models/speech-<key>  (or the source on any problem)

* The bind-mounted folder stays the single source of truth (rollback with one variable still works: SPEECH_MODEL_DIR / THAISLM_MODELS_DIR).
* key = hash of every file's (relative path, size, mtime): an unchanged folder costs a few stat calls; a changed folder is copied again —
  unchanged files are hard-linked from the previous copy, so editing config.json re-syncs instantly.
* Integrity: each copied file is hashed while it is read from the source and hashed again from the volume; a mismatch → the source is used.
  The SHA-256 of every file is kept in <copy>/.sync.json. A copy becomes visible only complete (written to a temporary folder, then renamed).
* Several replicas (--scale sign-api=3) share the volume: one copies, the others wait on a file lock.
* Keeps the `keep` newest copies per label (quick rollback), deletes older ones.
* Never raises: any problem (no volume, read-only, disk full) → the original folder, exactly as before. MODEL_CACHE= (empty) turns it off.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

CHUNK = 8 << 20


def _manifest(src: Path) -> dict:
    out = {}
    for p in sorted(src.rglob("*")):
        if p.is_file() and not p.name.startswith(".sync"):
            st = p.stat()
            out[p.relative_to(src).as_posix()] = [st.st_size, st.st_mtime_ns]
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def _copy(a: Path, b: Path) -> str:
    """Copy a → b, return the SHA-256 of what was read from a; verify b's own SHA-256 (read back from the volume)."""
    h = hashlib.sha256()
    b.parent.mkdir(parents=True, exist_ok=True)
    with open(a, "rb") as fa, open(b, "wb") as fb:
        for chunk in iter(lambda: fa.read(CHUNK), b""):
            h.update(chunk)
            fb.write(chunk)
        fb.flush()
        os.fsync(fb.fileno())
    d = h.hexdigest()
    if _sha(b) != d:
        raise IOError(f"checksum mismatch after copy: {a}")
    return d


class _Lock:
    def __init__(self, path: Path):
        self.path, self.f = path, None

    def __enter__(self):
        self.f = open(self.path, "a+")
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:                       # Windows host run: one process, no lock needed
            pass
        return self

    def __exit__(self, *a):
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        except ImportError:
            pass
        self.f.close()


def local_copy(src, cache_root=None, label="model", keep=2, log=print) -> Path:
    """The folder to load `src` from: its verified copy on the cache volume, or `src` itself when the cache is off / unusable."""
    _log = log

    def log(msg):                                   # a logging problem must never turn the cache off
        try:
            _log(msg)
        except Exception:  # noqa: BLE001
            pass
    src = Path(src)
    root = Path(cache_root if cache_root is not None else os.environ.get("MODEL_CACHE", ""))
    if not str(cache_root if cache_root is not None else os.environ.get("MODEL_CACHE", "")) or not src.is_dir():
        return src
    try:
        root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        man = _manifest(src)
        if not man:
            return src
        key = hashlib.sha1(json.dumps(man, sort_keys=True).encode()).hexdigest()[:12]
        dst = root / f"{label}-{key}"
        if (dst / ".sync.json").exists():
            log(f"model cache: {src} -> {dst} (up to date, {time.time() - t0:.2f} s)")
            return dst
        with _Lock(root / f".{label}.lock"):
            if (dst / ".sync.json").exists():                       # another replica finished it while we waited
                return dst
            prev = {}
            for d in sorted(root.glob(f"{label}-*"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    prev = dict(dir=d, **json.loads((d / ".sync.json").read_text()))
                    break
                except Exception:  # noqa: BLE001
                    continue
            tmp = root / f".tmp-{label}-{key}-{os.getpid()}"
            shutil.rmtree(tmp, ignore_errors=True)
            sums, n_link, n_copy = {}, 0, 0
            for rel, (size, mtime) in man.items():
                a, b = src / rel, tmp / rel
                old = prev.get("files", {}).get(rel)
                if old and old[:2] == [size, mtime]:
                    b.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(prev["dir"] / rel, b)
                        sums[rel] = old[2]
                        n_link += 1
                        continue
                    except OSError:
                        pass
                sums[rel] = _copy(a, b)
                n_copy += 1
            if _manifest(src) != man:                                 # the folder changed while we copied → do not publish a mixed copy
                shutil.rmtree(tmp, ignore_errors=True)
                log(f"model cache: {src} changed during the copy - loading it directly")
                return src
            (tmp / ".sync.json").write_text(json.dumps(dict(source=str(src), key=key, created=time.time(),
                                                            files={r: [*man[r], sums[r]] for r in man}), indent=0))
            shutil.rmtree(dst, ignore_errors=True)
            os.rename(tmp, dst)
            old_dirs = sorted((d for d in root.glob(f"{label}-*") if d != dst), key=lambda p: p.stat().st_mtime, reverse=True)
            for d in old_dirs[max(keep - 1, 0):]:
                shutil.rmtree(d, ignore_errors=True)
            log(f"model cache: {src} -> {dst} ({n_copy} files copied + verified, {n_link} linked, {time.time() - t0:.1f} s)")
            return dst
    except Exception as e:  # noqa: BLE001
        log(f"model cache: off for {src} ({type(e).__name__}: {e}) - loading it directly")
        return src
