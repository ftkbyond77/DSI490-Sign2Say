import 'dart:typed_data';

const bool webAudio = false;
void unlockWebAudio() {}
Future<void> playWebWav(Uint8List wav) async => throw UnsupportedError('web audio');
void stopWebAudio() {}
