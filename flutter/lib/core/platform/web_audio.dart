// Voice playback for the web build: iPhone Safari (and Chrome's autoplay rule) only lets a page make sound after a tap. Live mode speaks when
// the hands go down — no tap — so, like the website (lib/audio.ts unlockAudio), one Web Audio context is unlocked on a tap and every sentence
// plays through it. Phones (Android / iOS native) use audioplayers as before.
export 'web_audio_none.dart' if (dart.library.js_interop) 'web_audio_web.dart';
