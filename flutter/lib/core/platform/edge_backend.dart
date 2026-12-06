// The on-device landmark extractor behind core/edge.dart: Android = the native plugin (MethodChannel), the web build (/m/) = the website's own
// MediaPipe worker in the browser (edge_web.dart). Both speak the same methods and send the same per-frame events, so the engine is one.
import 'package:flutter/widgets.dart';

export 'edge_backend_none.dart' if (dart.library.js_interop) 'edge_web.dart';

/// A browser (or other non-channel) implementation of the edge methods: open / close / warm / face / extractFile / cancel.
abstract class EdgeBackend {
  Stream<Map<Object?, Object?>> get events;
  Future<Map<String, Object?>?> call(String method, Map<String, Object?> args);

  /// The camera preview (the analysed picture with its landmarks).
  Widget preview(int texture);
}
