import 'dart:async';
import 'dart:convert';

import 'package:camera/camera.dart' show XFile;
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';

import 'edge.dart';
import 'models.dart';
import 'platform/gz.dart';
import 'rules.dart';
import 'settings.dart';

/// A readable failure for the screens (Thai), with whether a retry may help.
class ApiError implements Exception {
  const ApiError(this.message, {this.retry = true, this.status});
  final String message;
  final bool retry;
  final int? status;
  @override
  String toString() => message;
}

/// Progress of one translation: a server stage ("received", "mediapipe", "tagger", "spotting", "face", "language", "tts") and 0–1.
class Progress {
  const Progress(this.stage, this.p);
  final String stage;
  final double p;
}

class ServiceState {
  const ServiceState(this.ok, this.detail);
  final bool ok;
  final String detail;
}

class ServerStatus {
  const ServerStatus({required this.sign, required this.voice, required this.text2sign, required this.checkedAt});
  final ServiceState sign, voice, text2sign;
  final DateTime checkedAt;
  bool get anyUp => sign.ok || voice.ok || text2sign.ok;
}

/// The ThaiSLM gateway (docker-compose.yml): the same endpoints the web uses. Stateless; one instance per server address.
class ThaiSlmApi {
  ThaiSlmApi(this.base);
  final String base;
  final http.Client _client = http.Client();

  Uri _u(String path, [Map<String, String>? q]) => Uri.parse('$base$path').replace(queryParameters: q);

  void close() => _client.close();

  static ApiError _wrap(Object e) {
    if (e is ApiError) return e;
    if (e is TimeoutException) return const ApiError('เซิร์ฟเวอร์ตอบช้าเกินไป — ลองอีกครั้ง');
    return const ApiError('เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ — ตรวจสอบอินเทอร์เน็ตหรือที่อยู่เซิร์ฟเวอร์ในการตั้งค่า');
  }

  static ApiError _statusError(int code, String body) {
    if (code == 503) return const ApiError('เซิร์ฟเวอร์กำลังเริ่มทำงาน — รอสักครู่แล้วลองใหม่', status: 503);
    if (code == 413) return const ApiError('ไฟล์ใหญ่เกินไป — ลองคลิปที่สั้นลง', retry: false, status: 413);
    if (code == 422) {
      String d = body;
      try {
        final j = jsonDecode(body);
        if (j is Map && j['detail'] != null) d = '${j['detail']}';
      } catch (_) {}
      return ApiError(d.contains('no frames') ? 'อ่านวิดีโอไม่ได้ — ลองถ่ายใหม่อีกครั้ง' : 'แปลไม่ได้: $d', retry: false, status: 422);
    }
    return ApiError('เซิร์ฟเวอร์ผิดพลาด ($code)', status: code);
  }

  // ------------------------------------------------------------------ health
  Future<ServiceState> _probe(String path, String Function(Map<String, dynamic>) describe) async {
    try {
      final r = await _client.get(_u(path)).timeout(const Duration(seconds: 5));
      if (r.statusCode == 503) return const ServiceState(false, 'กำลังเริ่ม');
      if (r.statusCode != 200) return ServiceState(false, 'HTTP ${r.statusCode}');
      final j = jsonDecode(utf8.decode(r.bodyBytes));
      if (j is Map<String, dynamic> && j['ok'] != false) return ServiceState(true, describe(j));
      return const ServiceState(false, 'กำลังเริ่ม');
    } catch (_) {
      return const ServiceState(false, 'ติดต่อไม่ได้');
    }
  }

  Future<ServerStatus> status() async {
    final r = await Future.wait([
      _probe('/api/v1/health', (j) => 'พร้อม'),
      _probe('/tts/v1/health', (j) => '${j['engine'] ?? 'พร้อม'}'),
      _probe('/t2s/health', (j) => j['signs'] != null ? '${j['signs']} ท่า' : 'พร้อม'),
    ]);
    return ServerStatus(sign: r[0], voice: r[1], text2sign: r[2], checkedAt: DateTime.now());
  }

  // ------------------------------------------------------------------ sign → text
  /// Upload a recorded clip; the server runs MediaPipe Holistic on it (the same model and settings as the web's upload path) and the
  /// sign model. Yields progress, then completes with the result (NDJSON stream: {"stage","p"}… then {"result"} or {"error"}).
  Stream<Object> translateVideo(XFile file, AppSettings s, {String source = 'camera'}) async* {
    final q = {
      'vocab': s.vocab,
      'llm': '${s.llm}',
      'speak': '${s.autoSpeak}',
      'speak_min_p': '${s.minP}',
      'voice': s.voice,
      'face_question': '${s.faceQuestion}',
      'alphabet': s.alphabet,
    };
    final req = http.MultipartRequest('POST', _u('/api/v1/translate/video/stream', q));
    final name = _fileName(file);
    if (kIsWeb) {
      final Uint8List bytes = await file.readAsBytes();
      req.files.add(http.MultipartFile.fromBytes('file', bytes, filename: name));
    } else {
      req.files.add(await http.MultipartFile.fromPath('file', file.path, filename: name));
    }
    yield const Progress('upload', 0.01);
    http.StreamedResponse res;
    try {
      res = await _client.send(req).timeout(const Duration(seconds: 120));
    } catch (e) {
      throw _wrap(e);
    }
    if (res.statusCode != 200) {
      throw _statusError(res.statusCode, await res.stream.bytesToString());
    }
    final lines = res.stream.transform(utf8.decoder).transform(const LineSplitter()).timeout(const Duration(seconds: 180));
    try {
      await for (final line in lines) {
        if (line.trim().isEmpty) continue;
        final m = jsonDecode(line);
        if (m is! Map) continue;
        if (m['result'] is Map) {
          yield TranslateResult.fromJson((m['result'] as Map).cast<String, dynamic>(), source: source);
          return;
        }
        if (m['error'] != null) {
          final st = m['status'] is int ? m['status'] as int : 500;
          throw _statusError(st, jsonEncode({'detail': m['error']}));
        }
        if (m['stage'] is String) yield Progress(m['stage'] as String, m['p'] is num ? (m['p'] as num).toDouble() : 0);
      }
    } catch (e) {
      throw _wrap(e);
    }
    throw const ApiError('การเชื่อมต่อหลุดก่อนได้ผลลัพธ์ — ลองอีกครั้ง');
  }

  static String _fileName(XFile f) {
    final n = f.name;
    if (n.contains('.') && !n.startsWith('blob')) return n;
    final mime = f.mimeType ?? '';
    final ext = mime.contains('mp4') ? 'mp4' : mime.contains('quicktime') ? 'mov' : mime.contains('webm') ? 'webm' : 'mp4';
    return 'clip.$ext';
  }

  // ------------------------------------------------------------------ sign → text from the phone's landmarks (edge extraction)
  /// The web's camera request (POST /v1/translate/stream, body = webapp/web/lib/api.ts translateFramesStream) built from landmarks the phone
  /// extracted: no video leaves the phone and the server runs no MediaPipe. gzip-compressed (lossless; the sign front decompresses it).
  /// Yields progress ("upload" first), then the result. [abort] completing cancels the request (the live mode's early request).
  Stream<Object> translateFrames(List<LmFrame> frames, int width, int height, AppSettings s,
      {List<double>? faceBaseline, List<FaceCrop> crops = const [], FaceInfo? face, String source = 'camera', Map<String, Object?>? perf,
      Future<void>? abort, void Function(RequestStats)? onStats}) async* {
    final t0 = frames.isEmpty ? 0.0 : frames.first.t;
    final sw = Stopwatch()..start();
    final body = <String, Object?>{
      'frames': [for (final f in frames) f.toJson(t0)],
      'width': width, 'height': height, 'vocab': s.vocab, 'llm': s.llm, 'speak': s.autoSpeak, 'speak_min_p': s.minP, 'voice': s.voice,
      'face_question': s.faceQuestion, 'face_baseline': faceBaseline, 'user_bank': const [], 'alphabet': s.alphabet,
      if (crops.isNotEmpty) 'face_crops': [for (final c in crops) c.toJson(t0, with96: face?.wants96 ?? true, withPts: face?.wantsPts ?? true)],
      ...?perf,
    };
    final raw = utf8.encode(jsonEncode(body));
    final gz = await gzipBytes(raw);
    final encMs = sw.elapsedMicroseconds / 1000;
    final req = http.AbortableRequest('POST', _u('/api/v1/translate/stream'), abortTrigger: abort);
    req.headers['content-type'] = 'application/json';
    if (gz != null) req.headers['content-encoding'] = 'gzip';
    req.bodyBytes = gz ?? raw;
    yield const Progress('upload', 0.01);
    http.StreamedResponse res;
    final up = Stopwatch()..start();
    try {
      res = await _client.send(req).timeout(const Duration(seconds: 90));
    } catch (e) {
      throw _wrap(e);
    }
    onStats?.call(RequestStats(raw.length, (gz ?? raw).length, encMs, up.elapsedMicroseconds / 1000));
    if (res.statusCode != 200) throw _statusError(res.statusCode, await res.stream.bytesToString());
    yield* _ndjson(res, source);
  }

  Stream<Object> _ndjson(http.StreamedResponse res, String source) async* {
    final lines = res.stream.transform(utf8.decoder).transform(const LineSplitter()).timeout(const Duration(seconds: 120));
    try {
      await for (final line in lines) {
        if (line.trim().isEmpty) continue;
        final m = jsonDecode(line);
        if (m is! Map) continue;
        if (m['result'] is Map) {
          yield TranslateResult.fromJson((m['result'] as Map).cast<String, dynamic>(), source: source);
          return;
        }
        if (m['error'] != null) {
          final st = m['status'] is int ? m['status'] as int : 500;
          throw _statusError(st, jsonEncode({'detail': m['error']}));
        }
        if (m['stage'] is String) yield Progress(m['stage'] as String, m['p'] is num ? (m['p'] as num).toDouble() : 0);
      }
    } catch (e) {
      throw _wrap(e);
    }
    throw const ApiError('การเชื่อมต่อหลุดก่อนได้ผลลัพธ์ — ลองอีกครั้ง');
  }

  /// v10 streaming recognition, one socket per live utterance (WS /v1/live, webapp/web/lib/api.ts openLive).
  LiveSocket openLive(int width, int height, AppSettings s, void Function(LiveWords) onWords) =>
      LiveSocket(Uri.parse(base.replaceFirst(RegExp('^http'), 'ws')).replace(path: '/api/v1/live'), width, height, s, onWords);

  /// /v1/info: the model and its live rules (v12: preroll 1.5 s, tail 0.8 s, wrist grace, cap cut).
  Future<ModelInfo?> info() async {
    try {
      final r = await _client.get(_u('/api/v1/info')).timeout(const Duration(seconds: 8));
      if (r.statusCode != 200) return null;
      final j = jsonDecode(utf8.decode(r.bodyBytes));
      return j is Map ? ModelInfo(j.cast<String, dynamic>()) : null;
    } catch (_) {
      return null;
    }
  }

  /// /v1/face/info: the face branch's crop rule and what it wants (96 px picture, the 68 points).
  Future<FaceInfo?> faceInfo() async {
    try {
      final r = await _client.get(_u('/api/v1/face/info')).timeout(const Duration(seconds: 8));
      if (r.statusCode != 200) return null;
      final j = jsonDecode(utf8.decode(r.bodyBytes));
      return j is Map && j['ok'] == true ? FaceInfo(j.cast<String, dynamic>()) : null;
    } catch (_) {
      return null;
    }
  }

  /// /v1/face: the live expression label of the camera overlay (crops + the previous smoother state → smoothed label + new state).
  Future<Map<String, dynamic>?> faceLive(List<FaceCrop> crops, Object? state, FaceInfo f) async {
    try {
      final body = jsonEncode({'crops': [for (final c in crops) c.toJson(0, with96: f.wants96, withPts: f.wantsPts)], 'state': state});
      final r = await _client.post(_u('/api/v1/face'), headers: {'content-type': 'application/json'}, body: body).timeout(const Duration(seconds: 5));
      if (r.statusCode != 200) return null;
      final j = jsonDecode(utf8.decode(r.bodyBytes));
      return j is Map ? j.cast<String, dynamic>() : null;
    } catch (_) {
      return null;
    }
  }

  // ------------------------------------------------------------------ voice
  /// Speak a text (a "…" in it = a pause). Returns WAV bytes.
  Future<Uint8List> speak(String text, {String voice = 'male', String? emotion, double? intensity}) async {
    final body = <String, Object>{'text': text, 'voice': voice};
    if (emotion != null && emotion.isNotEmpty) {
      body['emotion'] = emotion;
      body['intensity'] = intensity ?? 0.5;
    }
    http.Response r;
    try {
      r = await _client
          .post(_u('/tts/v1/speak'), headers: {'content-type': 'application/json'}, body: jsonEncode(body))
          .timeout(const Duration(seconds: 90));
    } catch (e) {
      throw _wrap(e);
    }
    if (r.statusCode == 400) throw const ApiError('ไม่มีคำให้ออกเสียง', retry: false);
    if (r.statusCode != 200) throw ApiError('เสียงพูดยังไม่พร้อม (${r.statusCode})', status: r.statusCode);
    return r.bodyBytes;
  }

  void warmVoice() {
    _client.post(_u('/tts/v1/warm')).timeout(const Duration(seconds: 5)).then((_) {}, onError: (_) {});
  }

  // ------------------------------------------------------------------ text → sign
  Future<T2SResult> textToSign(String text, {String grammar = 'tsl51'}) async {
    http.Response r;
    try {
      r = await _client
          .post(_u('/t2s/translate'), headers: {'content-type': 'application/json'}, body: jsonEncode({'text': text, 'lang': 'auto', 'grammar': grammar}))
          .timeout(const Duration(seconds: 60));
    } catch (e) {
      throw _wrap(e);
    }
    if (r.statusCode != 200) throw _statusError(r.statusCode, utf8.decode(r.bodyBytes));
    return T2SResult.fromJson((jsonDecode(utf8.decode(r.bodyBytes)) as Map).cast<String, dynamic>());
  }

  Future<List<String>> examples() async {
    try {
      final r = await _client.get(_u('/t2s/examples')).timeout(const Duration(seconds: 5));
      if (r.statusCode != 200) return const [];
      final j = jsonDecode(utf8.decode(r.bodyBytes));
      return (j is Map && j['examples'] is List) ? (j['examples'] as List).whereType<String>().toList() : const [];
    } catch (_) {
      return const [];
    }
  }

  /// The web's avatar page for a text (/text?q=… signs it right away) — the 3D avatar runs there.
  Uri avatarPage(String text) => _u('/text', {'q': text});
}

class RequestStats {
  const RequestStats(this.jsonBytes, this.sentBytes, this.encodeMs, this.headersMs);
  final int jsonBytes, sentBytes;
  final double encodeMs, headersMs;
}

class ModelInfo {
  ModelInfo(this.raw) : live = LiveRules.fromJson(raw['live']);
  final Map<String, dynamic> raw;
  final LiveRules live;
  String get version => '${raw['version'] ?? ''}';
}

class FaceInfo {
  FaceInfo(Map<String, dynamic> j)
      : scale = ((j['crop'] as Map?)?['scale'] as num?)?.toDouble() ?? 1.22,
        shiftUp = ((j['crop'] as Map?)?['shift_up'] as num?)?.toDouble() ?? 0.16,
        wants96 = j['wants_96'] == true,
        wantsPts = j['wants_pts'] == true;
  final double scale, shiftUp;
  final bool wants96, wantsPts;
}

/// Words read while signing: confirmed (final) and partial (may change) — the web's LiveWords.
class LiveWord {
  const LiveWord(this.word, this.status, this.p);
  final String word, status;
  final double p;
}

class LiveWords {
  LiveWords(this.confirmed, this.partial, this.isFinal);
  final List<LiveWord> confirmed, partial;
  final bool isFinal;
}

/// One live utterance's socket: frames go up as the camera sees them (queued until open, bounded), words come back; end() asks for the rest.
class LiveSocket {
  LiveSocket(Uri uri, int width, int height, AppSettings s, this.onWords) {
    try {
      final ch = WebSocketChannel.connect(uri);
      _ch = ch;
      ch.ready.then((_) {
        _open = true;
        ch.sink.add(jsonEncode({'hw': [height, width], 'vocab': s.vocab, 'alphabet': s.alphabet}));
        for (final m in _queue) {
          ch.sink.add(m);
        }
        _queue.clear();
        if (_closed) ch.sink.close();
      }, onError: (_) {});
      ch.stream.listen((ev) {
        final m = jsonDecode(ev as String);
        if (m is! Map) return;
        LiveWord w(Object? x) {
          final e = x is Map ? x : const {};
          return LiveWord('${e['word'] ?? ''}', '${e['status'] ?? ''}', (e['p'] as num?)?.toDouble() ?? 0);
        }
        _confirmed.addAll([for (final x in (m['confirmed'] as List? ?? const [])) w(x)]);
        if (!_closed) onWords(LiveWords(List.of(_confirmed), [for (final x in (m['partial'] as List? ?? const [])) w(x)], m['final'] == true));
      }, onError: (_) {}, cancelOnError: true);
    } catch (_) {
      _ch = null;
    }
  }

  final void Function(LiveWords) onWords;
  WebSocketChannel? _ch;
  final List<String> _queue = [];
  final List<LiveWord> _confirmed = [];
  bool _open = false, _done = false, _closed = false;
  double? _t0;

  void _post(String m) {
    final ch = _ch;
    if (ch == null || _closed) return;
    if (_open) {
      ch.sink.add(m);
    } else if (_queue.length < 2000) {
      _queue.add(m);
    }
  }

  void add(LmFrame f) {
    if (_done) return;
    _t0 ??= f.t;
    _post(jsonEncode(f.toJson(_t0!)));
  }

  void end() {
    if (_done) return;
    _post(jsonEncode({'end': true}));
    _done = true;
  }

  void pause() {
    if (!_done) _post(jsonEncode({'pause': true}));
  }

  void resume() {
    if (!_done) _post(jsonEncode({'pause': false}));
  }

  void close() {
    _done = true;
    _closed = true;
    try {
      if (_open) _ch?.sink.close();
    } catch (_) {}
  }
}
