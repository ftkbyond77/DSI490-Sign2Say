// /speak (อักษรเป็นเสียง): playback with a live reading of the sound for the voice orb. Its own AudioContext (unlocked by the click that
// asks for speech), so the other screens' player (lib/audio.ts) is untouched. One sound at a time: a new one stops the previous.
// Two sources: whole WAV/MP3 files (local voice, demos, replays) and a PCM16 stream (the OpenAI voice, played while it is still arriving).
let ctx: AudioContext | null = null;
let analyser: AnalyserNode | null = null;
let cur: { stop: () => void } | null = null;
let td: Float32Array<ArrayBuffer> | null = null;
let fd: Uint8Array<ArrayBuffer> | null = null;

function context(): AudioContext | null {
  try {
    if (!ctx) {
      ctx = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
      analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.55;
      analyser.minDecibels = -85; analyser.maxDecibels = -20;
      analyser.connect(ctx.destination);
      td = new Float32Array(analyser.fftSize);
      fd = new Uint8Array(analyser.frequencyBinCount);
    }
    return ctx;
  } catch { return null; }
}

/** Call inside a click handler, before any await: later playback is then allowed (Safari / Chrome autoplay rules). */
export function unlockPlayer() {
  const c = context();
  if (!c) return;
  if (c.state === "suspended") void c.resume();
  const b = c.createBuffer(1, 1, 22050), s = c.createBufferSource();
  s.buffer = b; s.connect(c.destination); s.start(0);
}

export function stopPlayback() {
  const c = cur; cur = null;
  c?.stop();
}

export const isPlaying = () => cur !== null;

/** Play encoded audio bytes (WAV / MP3); resolves when it ends or is stopped. */
export async function playBytes(bytes: ArrayBuffer, onStart?: () => void): Promise<void> {
  stopPlayback();
  const c = context();
  if (!c || !analyser) {                                    // no Web Audio: a plain <audio> element (no orb rhythm)
    const url = URL.createObjectURL(new Blob([bytes]));
    const a = new Audio(url);
    await new Promise<void>((ok) => {
      const done = () => { if (cur === me) cur = null; URL.revokeObjectURL(url); ok(); };
      const me = { stop: () => { a.pause(); done(); } };
      cur = me; a.onended = done; a.onerror = done;
      a.play().then(() => onStart?.(), done);
    });
    return;
  }
  if (c.state === "suspended") await c.resume();
  const audio = await c.decodeAudioData(bytes.slice(0));
  const src = c.createBufferSource();
  src.buffer = audio; src.connect(analyser);
  await new Promise<void>((ok) => {
    let ended = false;
    const done = () => { if (ended) return; ended = true; if (cur === me) cur = null; ok(); };
    const me = { stop: () => { try { src.onended = null; src.stop(); } catch { /* not started */ } done(); } };
    cur = me;
    src.onended = done;
    src.start(0); onStart?.();
  });
}

/** Play a PCM16 mono stream (fetch Response) while it arrives: chunks are scheduled back to back, so there are no gaps between them.
 *  Resolves with the whole sentence as a WAV file (for replay / download), or null when it was stopped. */
export async function playPcmStream(r: Response, rate: number, onStart?: () => void): Promise<ArrayBuffer | null> {
  stopPlayback();
  const c = context();
  if (!c || !analyser || !r.body) {                         // no Web Audio: wait for the whole sentence, then play it as a file
    const wav = pcmToWav(new Uint8Array(await r.arrayBuffer()), rate);
    await playBytes(wav, onStart);
    return wav;
  }
  if (c.state === "suspended") await c.resume();
  const reader = r.body.getReader();
  const srcs: AudioBufferSourceNode[] = [];
  const parts: Uint8Array[] = [];
  let next = 0, odd: number | null = null, stopped = false, started = false, pending: Float32Array<ArrayBuffer> = new Float32Array(0);
  const me = { stop: () => { stopped = true; reader.cancel().catch(() => {}); srcs.forEach((s) => { try { s.stop(); } catch { /* not started */ } }); } };
  cur = me;
  const schedule = (f: Float32Array<ArrayBuffer>, final: boolean) => {
    pending = concat(pending, f);
    // ≥ 120 ms per buffer (few nodes, still a quick start) — but never hold sound back while the queue is about to run dry
    if (!final && pending.length < rate * 0.12 && !(started && next - c.currentTime < 0.15)) return;
    if (!pending.length) return;
    const b = c.createBuffer(1, pending.length, rate);
    b.copyToChannel(pending, 0);
    pending = new Float32Array(0);
    const s = c.createBufferSource();
    s.buffer = b; s.connect(analyser!);
    next = Math.max(next, c.currentTime + 0.06);
    s.start(next); next += b.duration;
    srcs.push(s);
    if (!started) { started = true; onStart?.(); }
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (stopped) return null;
      if (value?.length) {
        parts.push(value);
        let bytes = value;
        if (odd !== null) { bytes = new Uint8Array(value.length + 1); bytes[0] = odd; bytes.set(value, 1); odd = null; }
        if (bytes.length % 2) { odd = bytes[bytes.length - 1]; bytes = bytes.subarray(0, bytes.length - 1); }
        const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), f = new Float32Array(bytes.length / 2);
        for (let i = 0; i < f.length; i++) f[i] = dv.getInt16(2 * i, true) / 32768;
        schedule(f, false);
      }
      if (done) break;
    }
    schedule(new Float32Array(0), true);
    if (!srcs.length) throw new Error("ไม่ได้รับเสียงจาก OpenAI");
    // until everything scheduled has played (by the audio clock: an `onended` set now may belong to a buffer that already ended), or stop()
    await new Promise<void>((ok) => {
      let timer = 0;
      const tick = () => { if (stopped || c.currentTime >= next - 0.01) ok(); else timer = window.setTimeout(tick, Math.max(20, (next - c.currentTime) * 1000)); };
      const halt = me.stop;
      me.stop = () => { halt(); window.clearTimeout(timer); ok(); };
      tick();
    });
  } finally { if (cur === me) cur = null; }
  if (stopped) return null;
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0; for (const p of parts) { all.set(p, o); o += p.length; }
  return pcmToWav(all, rate);
}

function concat(a: Float32Array<ArrayBuffer>, b: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> {
  if (!a.length) return b;
  const o = new Float32Array(a.length + b.length); o.set(a); o.set(b, a.length); return o;
}

export function pcmToWav(pcm: Uint8Array, rate: number): ArrayBuffer {
  const n = pcm.length - (pcm.length % 2), buf = new ArrayBuffer(44 + n), v = new DataView(buf);
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + n, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n, true);
  new Uint8Array(buf, 44).set(pcm.subarray(0, n));
  return buf;
}

/** 0..1 loudness of what is playing now (RMS, lightly expanded), 0 when silent. */
export function playbackLevel(): number {
  if (!cur || !analyser || !td) return 0;
  analyser.getFloatTimeDomainData(td);
  let s = 0;
  for (let i = 0; i < td.length; i++) s += td[i] * td[i];
  return Math.min(1, Math.sqrt(s / td.length) * 4.5);
}

export type Bands = { level: number; low: number; mid: number; high: number };
const SILENT: Bands = { level: 0, low: 0, mid: 0, high: 0 };
/** The sound split like a speaker sees it: low (voice fundamentals, 80–300 Hz) · mid (vowels, 300–2000 Hz) · high (consonants, 2–7 kHz), each 0..1. */
export function playbackBands(): Bands {
  if (!cur || !analyser || !fd || !ctx) return SILENT;
  analyser.getByteFrequencyData(fd);
  const hz = ctx.sampleRate / analyser.fftSize;
  const band = (a: number, b: number) => {
    const i0 = Math.max(1, Math.floor(a / hz)), i1 = Math.min(fd!.length - 1, Math.ceil(b / hz));
    let s = 0; for (let i = i0; i <= i1; i++) s += fd![i];
    return s / ((i1 - i0 + 1) * 255);
  };
  return { level: playbackLevel(), low: band(80, 300), mid: band(300, 2000), high: band(2000, 7000) };
}

/** The live spectrum (bytes 0..255 per bin, ~23 Hz each at 48 kHz), or null when nothing plays. The array is reused: read it right away. */
export function playbackSpectrum(): Uint8Array | null {
  if (!cur || !analyser || !fd) return null;
  analyser.getByteFrequencyData(fd);
  return fd;
}
