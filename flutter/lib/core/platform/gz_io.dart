import 'dart:io' show GZipCodec;
import 'dart:typed_data';

/// Level 6 (zlib default): ~2x smaller landmark JSON for a few ms of CPU. Lossless — the server reads the same bytes.
Future<Uint8List?> gzipBytes(List<int> raw) async => Uint8List.fromList(GZipCodec(level: 6).encode(raw));
