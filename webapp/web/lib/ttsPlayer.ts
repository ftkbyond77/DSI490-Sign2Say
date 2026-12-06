// /speak (อักษรเป็นเสียง): WAV playback with a live loudness reading for the voice orb. Its own AudioContext (unlocked by the click that
// asks for speech), so the other screens' player (lib/audio.ts) is untouched. One sound at a time: a new one stops the previous.
let ctx: AudioContext | null = null;
let analyser: AnalyserNode | null = null;
let cur: { src: AudioBufferSourceNode; done: () => void } | null = null;
let buf: Float32Array<ArrayBuffer> | null = null;

function context(): AudioContext | null {
  try {
    if (!ctx) {
      ctx = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
      analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.6;
      analyser.connect(ctx.destination);
      buf = new Float32Array(analyser.fftSize);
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
  if (!cur) return;
  const c = cur; cur = null;
  try { c.src.onended = null; c.src.stop(); } catch { /* already ended */ }
  c.done();
}

/** Play WAV bytes; resolves when it ends or is stopped. */
export async function playBytes(bytes: ArrayBuffer, onStart?: () => void): Promise<void> {
  stopPlayback();
  const c = context();
  if (!c || !analyser) {                                    // no Web Audio: a plain <audio> element (no orb level)
    const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    const a = new Audio(url);
    await a.play(); onStart?.();
    await new Promise<void>((ok) => { a.onended = () => ok(); a.onerror = () => ok(); });
    URL.revokeObjectURL(url);
    return;
  }
  if (c.state === "suspended") await c.resume();
  const audio = await c.decodeAudioData(bytes.slice(0));
  const src = c.createBufferSource();
  src.buffer = audio; src.connect(analyser);
  await new Promise<void>((ok) => {
    const done = () => { if (cur?.src === src) cur = null; ok(); };
    cur = { src, done };
    src.onended = done;
    src.start(0); onStart?.();
  });
}

/** 0..1 loudness of what is playing now (RMS, lightly expanded), 0 when silent. Cheap: read once per animation frame. */
export function playbackLevel(): number {
  if (!cur || !analyser || !buf) return 0;
  analyser.getFloatTimeDomainData(buf);
  let s = 0;
  for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
  return Math.min(1, Math.sqrt(s / buf.length) * 4.5);
}
