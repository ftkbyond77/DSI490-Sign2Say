import 'dart:async';
import 'dart:js_interop';
import 'dart:typed_data';

import 'package:web/web.dart' as web;

const bool webAudio = true;
web.AudioContext? _ctx;
web.AudioBufferSourceNode? _src;

/// Call inside a tap handler: resumes (or creates) the audio context and plays one silent sample — after that the page may speak any time.
void unlockWebAudio() {
  try {
    final c = _ctx ??= web.AudioContext();
    if (c.state == 'suspended') c.resume();
    final s = c.createBufferSource();
    s.buffer = c.createBuffer(1, 1, 22050);
    s.connect(c.destination);
    s.start();
  } catch (_) {}
}

Future<void> playWebWav(Uint8List wav) async {
  final c = _ctx ??= web.AudioContext();
  if (c.state == 'suspended') await c.resume().toDart;
  final buf = await c.decodeAudioData(Uint8List.fromList(wav).buffer.toJS).toDart;
  stopWebAudio();
  final s = c.createBufferSource();
  s.buffer = buf;
  s.connect(c.destination);
  final done = Completer<void>();
  s.onended = ((web.Event _) { if (!done.isCompleted) done.complete(); }).toJS;
  _src = s;
  s.start();
  await done.future;
}

void stopWebAudio() {
  try {
    _src?.stop();
  } catch (_) {}
  _src = null;
}
