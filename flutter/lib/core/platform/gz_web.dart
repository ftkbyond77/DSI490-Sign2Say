import 'dart:js_interop';
import 'dart:typed_data';

import 'package:web/web.dart' as web;

/// The browser's own gzip (CompressionStream: Chrome 80+, Safari 16.4+); null (= send plain JSON) where it does not exist.
Future<Uint8List?> gzipBytes(List<int> raw) async {
  try {
    final input = web.Blob([Uint8List.fromList(raw).toJS].toJS);
    final gz = input.stream().pipeThrough(web.CompressionStream('gzip') as web.ReadableWritablePair);
    final buf = await web.Response(gz).arrayBuffer().toDart;
    return buf.toDart.asUint8List();
  } catch (_) {
    return null;
  }
}
