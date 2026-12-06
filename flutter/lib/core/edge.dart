import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart' show Texture, Widget;

import 'platform/edge_backend.dart';

/// Hybrid edge–cloud: the phone runs MediaPipe (android/…/edge/EdgePlugin.kt, a port of the web's MediaPipe worker) and sends the server the
/// landmarks — the same request the web's camera path sends — instead of the video. Every model that decides a word stays on the server.
///
/// Available on Android (native plugin) and in the web build at /m/ (the website's MediaPipe worker in the browser: iPhone Safari, any phone
/// browser; needs https:// or localhost for the camera). iOS native keeps the cloud path until its port exists.
class Edge {
  Edge._();
  static const _m = MethodChannel('thaislm/edge');
  static const _e = EventChannel('thaislm/edge/frames');
  static final EdgeBackend? _web = webEdgeBackend();
  static bool get supported => _web != null || (!kIsWeb && defaultTargetPlatform == TargetPlatform.android);

  /// The camera preview widget for an open camera (Android: its texture; web: the video with its landmark overlay).
  static Widget preview(int texture) => _web?.preview(texture) ?? Texture(textureId: texture);

  /// Web calls fail like the plugin's (PlatformException codes: denied, extract, …) so the engine handles both the same way.
  static Future<Map<String, Object?>?> _call(String method, Map<String, Object?> args) async {
    final w = _web;
    if (w == null) return _m.invokeMapMethod<String, Object?>(method, args);
    try {
      return await w.call(method, args);
    } catch (e) {
      final s = '$e';
      throw PlatformException(code: s.contains('denied') ? 'denied' : s.contains('cancelled') ? 'cancelled' : method, message: s);
    }
  }

  static Stream<Map<Object?, Object?>>? _events;

  /// Every event of the native side (frames, file progress, errors). One broadcast stream for the app.
  static Stream<Map<Object?, Object?>> get events =>
      _events ??= _web?.events ?? _e.receiveBroadcastStream().where((e) => e is Map).cast<Map<Object?, Object?>>().asBroadcastStream();

  /// Loads the models in the background (≈ 0.5–2 s) so the camera opens at once later.
  static Future<String?> warm({String delegate = 'auto', bool fill = true}) async {
    if (!supported) return null;
    try {
      if (_web != null) return '${(await _call('warm', {'delegate': delegate}))?['delegate'] ?? ''}';
      return await _m.invokeMethod<String>('warm', {'delegate': delegate, 'fill': fill});
    } catch (e) {
      debugPrint('edge warm: $e');
      return null;
    }
  }

  /// Opens the camera (or replays a video file through the camera path) → texture id, frame size, delegate.
  static Future<EdgeOpen> open({bool front = true, String delegate = 'auto', bool fill = true, int maxFps = 0, double faceScale = 1.22,
      double faceShift = 0.16, bool face = true, String? replay, double replaySlow = 1, bool replayServerColors = false}) async {
    final r = await _call('open', {
      'lens': front ? 'front' : 'back', 'delegate': delegate, 'fill': fill, 'maxFps': maxFps, 'faceScale': faceScale, 'faceShift': faceShift,
      'face': face, 'replay': ?replay, 'replaySlow': replaySlow, 'replayServerColors': replayServerColors,
    });
    return EdgeOpen(r ?? const {});
  }

  static Future<void> close() async {
    try {
      await _call('close', {});
    } catch (_) {}
  }

  static Future<void> setFace(bool on) => _call('face', {'on': on});

  /// Upload mode: the phone reads the video file itself (the server's sampling: ≤ 25 fps on the frame timestamps, longest side ≤ 1280,
  /// a face crop every 0.2 s) → landmark frames + face crops. Progress arrives as {type: progress} events.
  static Future<EdgeFile> extractFile(String path,
      {double faceScale = 1.22, double faceShift = 0.16, String delegate = 'auto', bool fill = true, bool serverRead = true}) async {
    final r = await _call('extractFile',
        {'path': path, 'faceScale': faceScale, 'faceShift': faceShift, 'delegate': delegate, 'fill': fill, 'serverRead': serverRead});
    return EdgeFile(r ?? const {});
  }

  static Future<void> cancel() => _call('cancel', {});
}

class EdgeOpen {
  EdgeOpen(Map<String, Object?> m)
      : texture = (m['texture'] as num?)?.toInt(),
        width = (m['width'] as num?)?.toInt() ?? 0,
        height = (m['height'] as num?)?.toInt() ?? 0,
        delegate = '${m['delegate'] ?? ''}',
        replay = m['replay'] == true;
  final int? texture;
  final int width, height;
  final String delegate;
  final bool replay;
}

class EdgeFile {
  EdgeFile(Map<String, Object?> m)
      : width = (m['width'] as num?)?.toInt() ?? 0,
        height = (m['height'] as num?)?.toInt() ?? 0,
        ms = (m['ms'] as num?)?.toDouble() ?? 0,
        mpMs = (m['mp_ms'] as num?)?.toDouble() ?? 0,
        delegate = '${m['delegate'] ?? ''}',
        frames = [for (final f in (m['frames'] as List? ?? const [])) if (f is Float64List) LmFrame.fromVector(f)],
        crops = [for (final c in (m['crops'] as List? ?? const [])) if (c is Map) FaceCrop.fromMap(c)];
  final int width, height;
  final double ms, mpMs;
  final String delegate;
  final List<LmFrame> frames;
  final List<FaceCrop> crops;
}

/// One camera frame's landmarks — the web's LmFrame (lib/holistic.ts): t (ms), pose 33 × [x, y, z, vis], hands 21 × [x, y, z], face 68 × [x, y],
/// 52 blendshapes, fl = [left, right] filled by the full-frame hand fill. Empty lists = not seen. Values are the r4 doubles of the native side.
class LmFrame {
  LmFrame(this.t, this.pose, this.lh, this.rh, this.face, this.bs, this.fl);

  /// Native layout (Extractor.kt): [t, nPose, nL, nR, nFace, nBs, flL, flR | pose 132 | lh 63 | rh 63 | face 136 | bs 52].
  factory LmFrame.fromVector(Float64List v) {
    List<List<double>> pts(int at, int n, int d) => [for (var i = 0; i < n; i++) [for (var k = 0; k < d; k++) v[at + d * i + k]]];
    const pose = 8, lh = pose + 132, rh = lh + 63, face = rh + 63, bs = face + 136;
    final nP = v[1].toInt(), nL = v[2].toInt(), nR = v[3].toInt(), nF = v[4].toInt(), nB = v[5].toInt();
    final fl = (v[6] > 0 || v[7] > 0) ? [v[6].toInt(), v[7].toInt()] : null;
    return LmFrame(v[0], nP == 33 ? pts(pose, 33, 4) : const [], nL == 21 ? pts(lh, 21, 3) : const [], nR == 21 ? pts(rh, 21, 3) : const [],
        nF == 68 ? pts(face, 68, 2) : const [], nB > 0 ? [for (var k = 0; k < nB; k++) v[bs + k]] : const [], fl);
  }

  double t;
  final List<List<double>> pose, lh, rh, face;
  List<double> bs;
  final List<int>? fl;

  /// The request JSON of one frame, `t` relative to [t0] — the web's {t, pose, lh, rh, face, bs(, fl)}.
  Map<String, Object> toJson(double t0) => {
        't': _ms(t - t0), 'pose': pose, 'lh': lh, 'rh': rh, 'face': face, 'bs': bs,
        'fl': ?fl,
      };

  static num _ms(double v) => v == v.roundToDouble() ? v.round() : double.parse(v.toStringAsFixed(3));
}

/// A face picture for the face branch (late fusion only): 48 × 48 (+ 96 × 96) gray, face size px, hand-over-face share, the 68 points in px.
class FaceCrop {
  FaceCrop(this.t, this.g, this.g96, this.side, this.occ, this.pts);
  factory FaceCrop.fromMap(Map<Object?, Object?> m) => FaceCrop((m['t'] as num).toDouble(), m['g'] as Uint8List, m['g96'] as Uint8List?,
      (m['side'] as num?)?.toDouble() ?? 0, (m['occ'] as num?)?.toDouble() ?? 0, (m['pts'] as Float64List?));
  final double t;
  final Uint8List g;
  final Uint8List? g96;
  final double side, occ;
  final Float64List? pts;

  Map<String, Object> toJson(double t0, {bool with96 = true, bool withPts = true}) => {
        't': (t - t0).round(), 'g': base64Encode(g), 'side': side.round(), 'occ': occ,
        if (with96 && g96 != null) 'g96': base64Encode(g96!),
        if (withPts && pts != null) 'pts': pts!.toList(),
      };
}

/// One analysed camera frame as the native side reports it.
class EdgeFrame {
  EdgeFrame(Map<Object?, Object?> m)
      : frame = LmFrame.fromVector(m['f'] as Float64List),
        crop = m['crop'] is Map ? FaceCrop.fromMap(m['crop'] as Map<Object?, Object?>) : null,
        ms = (m['ms'] as num?)?.toDouble() ?? 0,
        holisticMs = (m['hol'] as num?)?.toDouble() ?? 0,
        fillMs = (m['fill'] as num?)?.toDouble() ?? 0,
        fps = (m['fps'] as num?)?.toInt() ?? 0,
        width = (m['w'] as num?)?.toInt() ?? 0,
        height = (m['h'] as num?)?.toInt() ?? 0,
        delegate = '${m['delegate'] ?? ''}';
  final LmFrame frame;
  final FaceCrop? crop;
  final double ms, holisticMs, fillMs;
  final int fps, width, height;
  final String delegate;
}
