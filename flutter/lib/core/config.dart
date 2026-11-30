import 'package:flutter/foundation.dart';

/// Where the app finds the ThaiSLM server (the gateway: /api → sign-api, /tts → voice, /t2s → text → sign, /text → avatar page).
///
/// Cloud-based: the phone records and shows; every model runs on the server. The address is chosen in this order:
///   1. the one saved in Settings (the user can point the app at any deployment),
///   2. `--dart-define=THAISLM_SERVER=https://…` (or `--dart-define-from-file=.env`) at build time — the deployed server,
///   3. a development default: the page's own origin on the web build (served by the gateway at /m/),
///      the host machine from the Android emulator (10.0.2.2), else localhost.
class AppConfig {
  static const String definedServer = String.fromEnvironment('THAISLM_SERVER');

  static String defaultServer() {
    if (definedServer.isNotEmpty) return normalize(definedServer);
    if (kIsWeb) return Uri.base.origin;
    if (defaultTargetPlatform == TargetPlatform.android) return 'http://10.0.2.2:8080';
    return 'http://localhost:8080';
  }

  /// "example.com:8080/" → "http://example.com:8080" (no trailing slash, a scheme always).
  static String normalize(String url) {
    var u = url.trim();
    if (u.isEmpty) return u;
    if (!u.startsWith(RegExp(r'https?://'))) u = 'http://$u';
    while (u.endsWith('/')) {
      u = u.substring(0, u.length - 1);
    }
    return u;
  }

  /// Longest clip the camera records (seconds); the server reads ≤ 25 frames per second whatever the camera's rate.
  static const int maxClipSeconds = 30;
  static const int minClipMs = 800;
}
