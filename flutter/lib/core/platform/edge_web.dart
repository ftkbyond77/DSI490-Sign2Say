// ThaiSLM Mobile, web build (/m/): MediaPipe in the BROWSER, through the website's own worker (webapp/web/public/workers/holistic.worker.js,
// served by the same gateway): the same model files, options, packing and hand fill as the website's camera path, so /m/ on an iPhone or any
// phone browser sends the server the landmarks the web sends. The events and results have exactly the shape of the Android plugin's
// (android/…/edge/EdgePlugin.kt), so core/engine.dart runs unchanged: live, start–stop, upload.
import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui_web' as ui_web;

import 'package:flutter/widgets.dart';
import 'package:web/web.dart' as web;

import 'edge_backend.dart';

EdgeBackend? webEdgeBackend() => _WebEdge.instance;

const _workerUrl = '/workers/holistic.worker.js?v=5'; // the website's worker (bump together with lib/detector.ts WORKER_URL)
const _viewType = 'thaislm-edge-camera';
const _profileKey = 'thaislm.m.mp.profile'; // the set-up that worked in this browser (the web's lib/mpProfile.ts rule: GPU kept, CPU 30 min)

// Frame vector layout = Extractor.kt: [t, nPose, nL, nR, nFace, nBs, flL, flR | pose 132 | lh 63 | rh 63 | face 136 | bs 52]
const _pose = 8, _lh = _pose + 132, _rh = _lh + 63, _face = _rh + 63, _bs = _face + 136, _size = _bs + 52;

class _WebEdge implements EdgeBackend {
  _WebEdge._() {
    ui_web.platformViewRegistry.registerViewFactory(_viewType, (int id) => _box);
    _box.style
      ..position = 'relative'
      ..width = '100%'
      ..height = '100%'
      ..backgroundColor = 'black'
      ..overflow = 'hidden';
    for (final el in [_video]) {
      el.style
        ..position = 'absolute'
        ..left = '0'
        ..top = '0'
        ..width = '100%'
        ..height = '100%'
        ..setProperty('object-fit', 'contain');
    }
    _video
      ..muted = true
      ..autoplay = true
      ..playsInline = true
      ..setAttribute('playsinline', '') // iOS Safari: play inline, never full screen
      ..setAttribute('muted', '');
    _box.append(_video);
  }
  static final _WebEdge instance = _WebEdge._();

  final _events = StreamController<Map<Object?, Object?>>.broadcast();
  @override
  Stream<Map<Object?, Object?>> get events => _events.stream;

  final web.HTMLDivElement _box = web.HTMLDivElement();
  final web.HTMLVideoElement _video = web.HTMLVideoElement();
  final web.HTMLCanvasElement _c96 = web.HTMLCanvasElement()..width = 96..height = 96;
  final web.HTMLCanvasElement _c48 = web.HTMLCanvasElement()..width = 48..height = 48;

  JSObject? _port; // a Worker, or the page-side stand-in (edge_main.js): postMessage / onmessage
  Future<String>? _ready;
  String _delegate = '';
  int _seq = 0;
  final Map<int, Completer<Map<String, Object?>?>> _waiting = {};

  web.MediaStream? _stream;
  int _gen = 0;
  bool _faceOn = true;
  double _faceScale = 1.22, _faceShift = 0.16;
  int _faceN = 0;
  double _lastCrop = -1e12;
  final List<double> _fpsWin = [];
  bool _cancel = false;

  @override
  Widget preview(int texture) => const HtmlElementView(viewType: _viewType);

  // ------------------------------------------------------------------------------------------------------------------ the worker
  /// MediaPipe in a Web Worker (the website's worker); where the browser's workers cannot run it (iPhone Safari: "Can't find variable:
  /// document"), the same worker code on the page (web/edge_main.js) — the website's own fallback (lib/detector.ts → main thread).
  Future<String> _init() => _ready ??= () async {
        try {
          if (Uri.base.queryParameters['edge'] == 'page') throw StateError('?edge=page');   // test switch: the page-side path
          return await _start(web.Worker(_workerUrl.toJS) as JSObject, inPage: false);
        } catch (e) {
          web.console.warn('[edge] worker unavailable, running MediaPipe on the page: $e'.toJS);
          try {
            // on the page (iPhone Safari) everything shares one tab's memory, which iOS keeps small: the website's main-thread set-up
            // (lib/holistic.ts: Holistic only, no full-frame hand fill). GPU first (on the CPU an iPhone needed ~500 ms a frame = 2-3 fps);
            // if the page gets killed while the GPU starts, the app's crash guard asks for the CPU next time (Settings: cpu).
            return await _start(await _pagePort(), inPage: true, prefer: _want == 'cpu' ? 'CPU' : 'GPU', fill: false);
          } catch (e2) {
            _ready = null;
            rethrow;
          }
        }
      }();

  bool inPage = false;

  Future<JSObject> _pagePort() async {
    final w = web.window as JSObject;
    if (!w.has('thaislmMainThreadWorker')) {
      final done = Completer<void>();
      final sc = web.HTMLScriptElement()..src = Uri.base.resolve('edge_main.js').toString();
      sc.onload = ((web.Event _) => done.complete()).toJS;
      sc.onerror = ((web.Event _) { if (!done.isCompleted) done.completeError(StateError('edge_main.js did not load')); }).toJS;
      web.document.head!.append(sc);
      await done.future;
    }
    final p = w.callMethod<JSPromise<JSObject>>('thaislmMainThreadWorker'.toJS, _workerUrl.toJS);
    return p.toDart;
  }

  String _want = 'auto'; // Settings → MediaPipe บนเครื่อง (auto | gpu | cpu)

  Future<String> _start(JSObject port, {required bool inPage, String? prefer, bool fill = true}) async {
    _port = port;
    final ready = Completer<String>();
    port['onmessage'] = ((JSObject e) {
      final d = e['data']?.dartify();
      if (d is! Map) return;
      switch (d['type']) {
        case 'ready':
          _delegate = '${d['delegate']}${inPage ? ' (page)' : ''}';
          _remember('${d['remember'] ?? ''}');
          if (!ready.isCompleted) ready.complete(_delegate);
        case 'fail':
          if (!ready.isCompleted) ready.completeError(StateError('${d['message']}'));
        case 'frame':
          final c = _waiting.remove((d['id'] as num).toInt());
          c?.complete({'frame': d['frame'], 'bs': d['bs']});
        case 'error':
          final c = _waiting.remove((d['id'] as num).toInt());
          c?.complete(null);
      }
    }).toJS;
    port['onerror'] = ((JSObject e) {
      if (!ready.isCompleted) ready.completeError(StateError('MediaPipe worker failed to start'));
    }).toJS;
    port.callMethod('postMessage'.toJS,
        {'type': 'init', 'prefer': prefer ?? (_want == 'cpu' ? 'CPU' : 'GPU'), 'last': _remembered(), 'recover': false, 'smooth': false, 'fill': fill}
            .jsify());
    try {
      final d = await ready.future.timeout(const Duration(seconds: 90));
      this.inPage = inPage;
      return d;
    } catch (e) {
      try {
        port.callMethod('terminate'.toJS);
      } catch (_) {}
      _port = null;
      rethrow;
    }
  }

  String? _remembered() {
    try {
      final v = web.window.localStorage.getItem(_profileKey);
      if (v == null) return null;
      final p = v.split('|');
      final ua = web.window.navigator.userAgent;
      if (p.length < 3 || p[2] != ua.hashCode.toString()) return null;
      if (p[0] == 'CPU' && DateTime.now().millisecondsSinceEpoch - int.parse(p[1]) > 30 * 60 * 1000) return null;
      return p[0];
    } catch (_) {
      return null;
    }
  }

  void _remember(String setup) {
    if (setup.isEmpty) return;
    try {
      web.window.localStorage.setItem(_profileKey, '$setup|${DateTime.now().millisecondsSinceEpoch}|${web.window.navigator.userAgent.hashCode}');
    } catch (_) {}
  }

  /// One picture → the worker → its packed frame (web LmFrame JSON) or null.
  Future<Map<String, Object?>?> _detect(web.ImageBitmap bmp, double t, bool face) {
    final id = ++_seq;
    final c = Completer<Map<String, Object?>?>();
    _waiting[id] = c;
    final msg = {'type': 'detect', 'id': id, 't': t, 'face': face}.jsify() as JSObject;
    msg['bmp'] = bmp;
    _port!.callMethod('postMessage'.toJS, msg, [bmp].toJS);
    return c.future.timeout(const Duration(seconds: 10), onTimeout: () {
      _waiting.remove(id);
      return null;
    });
  }

  // ------------------------------------------------------------------------------------------------------------------ methods
  @override
  Future<Map<String, Object?>?> call(String method, Map<String, Object?> a) async {
    if (a['delegate'] is String) _want = a['delegate'] as String;
    switch (method) {
      case 'warm':
        return {'delegate': await _init()};
      case 'face':
        _faceOn = a['on'] != false;
        return null;
      case 'cancel':
        _cancel = true;
        return null;
      case 'close':
        _stop();
        return null;
      case 'open':
        return _open(a);
      case 'extractFile':
        return _extractFile(a);
    }
    throw UnsupportedError(method);
  }

  void _stop() {
    _gen++;
    final s = _stream;
    _stream = null;
    if (s != null) {
      for (final t in s.getTracks().toDart) {
        t.stop();
      }
    }
    _video.srcObject = null;
  }

  Future<Map<String, Object?>> _open(Map<String, Object?> a) async {
    _stop();
    final g = ++_gen;
    _faceScale = (a['faceScale'] as num?)?.toDouble() ?? 1.22;
    _faceShift = (a['faceShift'] as num?)?.toDouble() ?? 0.16;
    _faceOn = a['face'] != false;
    final front = a['lens'] != 'back';
    final delegate = await _init();
    final web.MediaStream s;
    try {
      s = await web.window.navigator.mediaDevices
          .getUserMedia(web.MediaStreamConstraints(
              video: {'facingMode': front ? 'user' : 'environment', 'width': {'ideal': inPage ? 960 : 1280}, 'height': {'ideal': inPage ? 540 : 720}}.jsify()!, audio: false.toJS))
          .toDart;
    } catch (e) {
      final msg = '$e';
      throw Exception(msg.contains('NotAllowed') || msg.contains('Permission') ? 'denied' : 'camera: $msg');
    }
    if (g != _gen) {
      for (final t in s.getTracks().toDart) {
        t.stop();
      }
      throw Exception('closed');
    }
    _stream = s;
    _video.srcObject = s;
    _box.style.transform = front ? 'scaleX(-1)' : 'none'; // the front camera shown as a mirror; Flutter mirrors its overlay the same way
    try {
      await _video.play().toDart;
    } catch (_) {}
    while (_video.videoWidth == 0 && g == _gen) {
      await Future<void>.delayed(const Duration(milliseconds: 30));
    }
    _faceN = 0;
    _lastCrop = -1e12;
    _fpsWin.clear();
    unawaited(_loop(g));
    return {'texture': 1, 'width': _video.videoWidth, 'height': _video.videoHeight, 'delegate': delegate, 'front': front};
  }

  /// One frame at a time (the web's loop): snapshot → worker → landmarks → face crop → overlay → one event. A slow phone runs at a lower
  /// rate, frames never pile up.
  Future<void> _loop(int g) async {
    while (g == _gen) {
      final next = Completer<void>();
      web.window.requestAnimationFrame(((JSNumber _) => next.complete()).toJS);
      await next.future;
      if (g != _gen || _video.readyState < 2) continue;
      final t0 = web.window.performance.now();
      try {
        final bmp = await web.window.createImageBitmap(_video).toDart;
        final r = await _detect(bmp, t0, _faceOn);
        if (g != _gen || r == null) continue;
        final f = _vector(r, t0);
        if (f == null) continue;
        Map<String, Object?>? crop;
        if (_faceOn && f[4] == 68 && _faceN++ % 3 == 0 && t0 - _lastCrop >= 180) {
          crop = _crop(_video, _video.videoWidth, _video.videoHeight, f, t0);
          if (crop != null) _lastCrop = t0;
        }
        final now = web.window.performance.now();
        _fpsWin.add(now);
        while (_fpsWin.isNotEmpty && now - _fpsWin.first > 1000) {
          _fpsWin.removeAt(0);
        }
        _events.add({
          'type': 'frame', 'f': f, 'crop': crop, 'ms': now - t0, 'hol': now - t0, 'fill': 0.0, 'fps': _fpsWin.length,
          'w': _video.videoWidth, 'h': _video.videoHeight, 'delegate': _delegate,
        });
      } catch (e) {
        await Future<void>.delayed(const Duration(milliseconds: 50));
      }
    }
  }

  /// The worker's packed frame {t, pose, lh, rh, face, bs, fl} (+ the CPU blendshapes of a GPU+CPU set-up) → the native vector layout.
  Float64List? _vector(Map<String, Object?> r, double t) {
    final fr = r['frame'];
    if (fr is! Map) return null;
    final v = Float64List(_size);
    v[0] = t;
    int put(String key, int at, int n, int d) {
      final pts = fr[key];
      if (pts is! List || pts.length != n) return 0;
      for (var i = 0; i < n; i++) {
        final p = pts[i] as List;
        for (var k = 0; k < d; k++) {
          v[at + d * i + k] = (p[k] as num).toDouble();
        }
      }
      return n;
    }

    v[1] = put('pose', _pose, 33, 4).toDouble();
    v[2] = put('lh', _lh, 21, 3).toDouble();
    v[3] = put('rh', _rh, 21, 3).toDouble();
    v[4] = put('face', _face, 68, 2).toDouble();
    final bs = (r['bs'] is List && (r['bs'] as List).isNotEmpty) ? r['bs'] as List : (fr['bs'] is List ? fr['bs'] as List : const []);
    for (var k = 0; k < math.min(52, bs.length); k++) {
      v[_bs + k] = (bs[k] as num).toDouble();
    }
    v[5] = math.min(52, bs.length).toDouble();
    final fl = fr['fl'];
    if (fl is List && fl.length == 2) {
      v[6] = (fl[0] as num).toDouble();
      v[7] = (fl[1] as num).toDouble();
    }
    return v;
  }

  // ------------------------------------------------------------------------------------------------------------------ face crop
  /// webapp/web/lib/expression.ts crop: the box from the 68 points (centre up by shift_up of the face height, side = extent × scale), drawn
  /// to 96 × 96 with high-quality smoothing, 48 from the 96, gray = round(.299 R + .587 G + .114 B); hand-over-face share; the points in px.
  Map<String, Object?>? _crop(web.CanvasImageSource src, int vw, int vh, Float64List f, double t) {
    var x0 = 1.0, y0 = 1.0, x1 = 0.0, y1 = 0.0;
    for (var k = 0; k < 68; k++) {
      final x = f[_face + 2 * k], y = f[_face + 2 * k + 1];
      x0 = math.min(x0, x); y0 = math.min(y0, y); x1 = math.max(x1, x); y1 = math.max(y1, y);
    }
    final cx = (x0 + x1) / 2 * vw, cy = ((y0 + y1) / 2 - (y1 - y0) * _faceShift) * vh;
    final side = math.max((x1 - x0) * vw, (y1 - y0) * vh) * _faceScale;
    if (!(side > 24)) return null;
    final a = _c96.getContext('2d', {'willReadFrequently': true}.jsify()) as web.CanvasRenderingContext2D;
    final b = _c48.getContext('2d', {'willReadFrequently': true}.jsify()) as web.CanvasRenderingContext2D;
    a.imageSmoothingEnabled = true;
    b.imageSmoothingEnabled = true;
    a.imageSmoothingQuality = 'high';
    b.imageSmoothingQuality = 'high';
    a.drawImage(src, cx - side / 2, cy - side / 2, side, side, 0, 0, 96, 96);
    b.drawImage(_c96, 0, 0, 48, 48);
    Uint8List gray(web.CanvasRenderingContext2D c, int n) {
      final d = c.getImageData(0, 0, n, n).data.toDart;
      final g = Uint8List(n * n);
      for (var i = 0; i < n * n; i++) {
        g[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]).round();
      }
      return g;
    }

    var occ = 0.0;
    for (final (n, at) in [(f[2].toInt(), _lh), (f[3].toInt(), _rh)]) {
      if (n != 21) continue;
      var m = 0;
      for (var j = 0; j < 21; j++) {
        final x = f[at + 3 * j], y = f[at + 3 * j + 1];
        if (x > x0 - 0.05 && x < x1 + 0.05 && y > y0 - 0.1 && y < y1 + 0.05) m++;
      }
      occ = math.max(occ, m / 21);
    }
    final pts = Float64List(136);
    for (var i = 0; i < 136; i++) {
      pts[i] = (f[_face + i] * (i.isEven ? vw : vh) * 10).round() / 10;
    }
    return {'t': t, 'g': gray(b, 48), 'g96': gray(a, 96), 'side': side.roundToDouble(), 'occ': (occ * 100).round() / 100, 'pts': pts};
  }

  // ------------------------------------------------------------------------------------------------------------------ video files
  double _fileBase = 1e7; // VIDEO-mode timestamps keep increasing across files and the camera (the web's onFile: base + t)

  /// Upload mode in the browser = the web's in-browser file path (useSignEngine onFile): frames at 1/25 s by seeking, the same worker;
  /// a face crop every 0.2 s where there is a face (the server's crops_from_video rule).
  Future<Map<String, Object?>> _extractFile(Map<String, Object?> a) async {
    _cancel = false;
    _faceScale = (a['faceScale'] as num?)?.toDouble() ?? 1.22;
    _faceShift = (a['faceShift'] as num?)?.toDouble() ?? 0.16;
    final delegate = await _init();
    final t0 = web.window.performance.now();
    final v = web.HTMLVideoElement()
      ..muted = true
      ..playsInline = true
      ..setAttribute('playsinline', '')
      ..preload = 'auto'
      ..src = '${a['path']}';
    final loaded = Completer<void>();
    v.onloadeddata = ((web.Event _) { if (!loaded.isCompleted) loaded.complete(); }).toJS;
    v.onerror = ((web.Event _) { if (!loaded.isCompleted) loaded.completeError(Exception('this browser cannot open the video')); }).toJS;
    v.load();
    await loaded.future.timeout(const Duration(seconds: 30));
    final dur = v.duration;
    final frames = <Float64List>[];
    final crops = <Map<String, Object?>>[];
    var lastCrop = -1e9, mpMs = 0.0;
    final base = _fileBase;
    final n = (dur * 25).floor();
    for (var i = 0; i <= n && !_cancel; i++) {
      final t = i / 25;
      final seeked = Completer<void>();
      v.onseeked = ((web.Event _) { if (!seeked.isCompleted) seeked.complete(); }).toJS;
      v.currentTime = t;
      await seeked.future.timeout(const Duration(seconds: 10), onTimeout: () {});
      final m0 = web.window.performance.now();
      final bmp = await web.window.createImageBitmap(v).toDart;
      final r = await _detect(bmp, base + t * 1000, false);
      mpMs += web.window.performance.now() - m0;
      final f = r == null ? null : _vector(r, t * 1000);
      if (f != null) {
        frames.add(f);
        if (f[4] == 68 && t - lastCrop >= 0.2 - 1e-6) {
          final c = _crop(v, v.videoWidth, v.videoHeight, f, t * 1000);
          if (c != null) {
            crops.add(c);
            lastCrop = t;
          }
        }
      }
      if (i % 5 == 0) _events.add({'type': 'progress', 'p': i / math.max(1, n)});
    }
    _fileBase = base + dur * 1000 + 1000;
    final vw = v.videoWidth, vh = v.videoHeight;
    v.src = '';
    if (_cancel) throw Exception('cancelled');
    return {
      'width': vw, 'height': vh, 'frames': frames, 'crops': crops, 'ms': web.window.performance.now() - t0, 'mp_ms': mpMs,
      'fps': 25.0, 'delegate': delegate,
    };
  }
}
