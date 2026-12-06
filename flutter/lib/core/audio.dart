import 'dart:async';

import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';

import 'platform/web_audio.dart';

/// Plays the voice (WAV bytes from the tts service). One player for the app: a new sentence stops the previous one.
class Voice {
  Voice._();
  static final Voice instance = Voice._();

  AudioPlayer? _player;
  final ValueNotifier<bool> playing = ValueNotifier(false);
  StreamSubscription<void>? _done;

  AudioPlayer get _p {
    final p = _player ??= AudioPlayer(playerId: 'thaislm-voice');
    _done ??= p.onPlayerComplete.listen((_) => playing.value = false);
    return p;
  }

  /// Web build: call from a tap so later sentences (live mode: no tap) may play — see platform/web_audio.dart.
  void unlock() => unlockWebAudio();

  Future<void> play(Uint8List wav) async {
    if (webAudio) {
      playing.value = true;
      try {
        await playWebWav(wav);
      } finally {
        playing.value = false;
      }
      return;
    }
    try {
      await _p.stop();
      playing.value = true;
      await _p.play(BytesSource(wav, mimeType: 'audio/wav'));
    } catch (e) {
      playing.value = false;
      debugPrint('voice: $e');
      rethrow;
    }
  }

  Future<void> stop() async {
    playing.value = false;
    if (webAudio) return stopWebAudio();
    try {
      await _player?.stop();
    } catch (_) {}
  }
}
