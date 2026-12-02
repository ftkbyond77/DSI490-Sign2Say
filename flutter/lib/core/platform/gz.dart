// gzip for request bodies (lossless; the sign front decompresses): dart:io on phones, the browser's CompressionStream on the web build.
export 'gz_none.dart' if (dart.library.io) 'gz_io.dart' if (dart.library.js_interop) 'gz_web.dart';
