import 'dart:async';
import 'dart:collection';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show PlatformException;

import 'api.dart';
import 'audio.dart';
import 'edge.dart';
import 'models.dart';
import 'rules.dart';
import 'settings.dart';

enum EngineStatus { idle, loading, camera, recording, processing }

enum EngineMode { live, manual }

enum LiveState { waiting, signing, processing }

/// The phone's sign → text engine = the web's useSignEngine (webapp/web/lib/useSignEngine.ts) on landmarks the phone extracted itself.
///
///   * live mode: a real hand raised for 250 ms starts an utterance (with the model's pre-roll), its frames stream to WS /v1/live (words appear
///     while signing), hands down for the end wait (0.9 / 1.5 / 2.5 s) ends it; the same request is sent EARLY (0.5 s / the tail after the
///     hands go down) and used when nothing changed — the words, statuses and sentence are exactly what the end-of-sentence request gives;
///   * start–stop: the frames between Start and Stop (already extracted while recording: nothing is left to do after Stop but the request);
///   * upload: the phone reads the video file itself (Edge.extractFile) and sends the landmarks.
/// Every model decision is the server's; this class only cuts utterances and moves data, by the web's rules (core/rules.dart).
class SignEngine extends ChangeNotifier {
  SignEngine(this._st);
  final AppState _st;
  ThaiSlmApi get api => _st.api;
  AppSettings get s => _st.settings;

  // ---------------------------------------------------------------------------------------------------------------------------- state
  EngineStatus status = EngineStatus.idle;
  EngineMode mode = EngineMode.live;
  LiveState liveState = LiveState.waiting;
  String liveNote = '', error = '', delegate = '';
  LiveWords? liveWords;
  bool handsLost = false, framingClose = false;
  bool noBody = false; // no body found for ~1.5 s: Holistic needs the shoulders to look for the hands (framing hint)
  double _lastBody = 0;
  int fps = 0, nFrames = 0, width = 0, height = 0;
  int? texture;
  double frameMs = 0;
  Progress? progress;
  TranslateResult? last;
  LmFrame? frame; // the last analysed frame (the overlay paints it)
  String? expression; // the face model's smoothed label (overlay), null = none yet
  double expressionConf = 0;
  ModelInfo? model;
  FaceInfo? face;
  String speaking = '';
  final List<Map<String, Object?>> timings = []; // one row per utterance: the [lat] marks (benchmarks read it)
  void Function(TranslateResult r)? onResult;

  LiveRules get rules => model?.live ?? const LiveRules();

  static const _upMs = 250; // hands up this long → an utterance starts
  static const _maxMs = 20000;
  static const _specAfterMs = 500;
  static const _baselineFrames = 75;

  StreamSubscription<Map<Object?, Object?>>? _sub;
  final List<LmFrame> _rec = [];
  final List<List<double>> _rest = [];
  final ListQueue<FaceCrop> _crops = ListQueue(); // the last ~70 s of face crops: an utterance takes its own from here
  final List<FaceCrop> _pending = [];
  bool _faceBusy = false;
  Object? _faceState;
  DateTime _faceFresh = DateTime(0);
  final List<bool> _handHist = [];
  final ListQueue<(double, bool)> _scale = ListQueue();
  final Stopwatch _clock = Stopwatch()..start();
  int _gen = 0;

  // live utterance state (web `live` ref)
  bool _signing = false;
  final List<LmFrame> _pre = [], _utt = [];
  double _upSince = 0, _lastUp = 0, _lastReal = 0, _start = 0;
  double _lastUpWall = 0; // engine clock when the last hands-up frame arrived (the latency marks use one clock)
  LiveSocket? _ws;
  _Spec? _spec;
  (String, Future<Uint8List>)? _prefetch;
  Map<String, Object?>? _row;

  double get _now => _clock.elapsedMicroseconds / 1000.0;

  void _lat(String name, [double? t]) {
    final v = t ?? _now;
    _row?[name] = double.parse(v.toStringAsFixed(1));
    debugPrint('[lat] $name ${v.round()}');
  }

  // ---------------------------------------------------------------------------------------------------------------------------- set-up
  /// Server info (live rules, the face crop rule): asked again until the server answers (it may still be starting).
  Future<void> loadInfo() async {
    model ??= await api.info();
    face ??= await api.faceInfo();
    notifyListeners();
  }

  /// Opens the camera (or a replay of [replay]) and starts reading frames.
  Future<bool> open({String? replay, bool front = true, double replaySlow = 1, bool replayServerColors = false}) async {
    if (!Edge.supported) {
      error = 'อุปกรณ์นี้ยังไม่รองรับการแยกจุดบนเครื่อง';
      notifyListeners();
      return false;
    }
    await close();
    final g = ++_gen;
    // a new camera session restarts the frame clock: nothing of the previous session may fall into this one's time windows
    _crops.clear();
    _pending.clear();
    _rec.clear();
    _handHist.clear();
    _scale.clear();
    _lastBody = 0;
    noBody = false;
    status = EngineStatus.loading;
    error = '';
    notifyListeners();
    unawaited(loadInfo());
    _sub = Edge.events.listen((e) {
      if (g != _gen) return;
      switch (e['type']) {
        case 'frame':
          _onFrame(EdgeFrame(e));
        case 'replayEnd':
          replayEnded?.call();
        case 'error':
          error = '${e['message']}';
          notifyListeners();
      }
    });
    try {
      await beginGpuTrial(_st);
      final f = face;
      final o = await Edge.open(front: front, delegate: s.effectiveDelegate, maxFps: s.edgeMaxFps, faceScale: f?.scale ?? 1.22, faceShift: f?.shiftUp ?? 0.16,
          replay: replay, replaySlow: replaySlow, replayServerColors: replayServerColors);
      if (g != _gen) return false;
      texture = o.texture;
      delegate = o.delegate;
      _st.update((x) => x.noteDelegate(o.delegate));
      width = o.width;
      height = o.height;
      status = EngineStatus.camera;
      notifyListeners();
      return true;
    } on PlatformException catch (e) {
      error = e.code == 'denied'
          ? 'ยังไม่ได้อนุญาตให้ใช้กล้อง — กด “ลองอีกครั้ง” แล้วเลือกอนุญาต (ถ้าไม่ขึ้นถาม: เปิดสิทธิ์กล้องให้แอปในการตั้งค่าของเครื่อง)'
          : 'เปิดกล้องไม่ได้: ${e.message ?? e.code}';
      status = EngineStatus.idle;
      notifyListeners();
      return false;
    } catch (e) {
      error = 'เปิดกล้องไม่ได้: $e';
      status = EngineStatus.idle;
      notifyListeners();
      return false;
    }
  }

  void Function()? replayEnded;

  Future<void> close() async {
    _gen++;
    _saveSpeed();
    await _sub?.cancel();
    _sub = null;
    _dropSpec();
    _resetLive();
    _ws?.close();
    _ws = null;
    liveWords = null;
    texture = null;
    frame = null;
    if (status != EngineStatus.idle) {
      status = EngineStatus.idle;
      notifyListeners();
    }
    await Edge.close();
  }

  void setMode(EngineMode m) {
    mode = m;
    if (status == EngineStatus.recording) status = EngineStatus.camera;
    _resetLive();
    _ws?.close();
    _ws = null;
    liveWords = null;
    liveNote = '';
    notifyListeners();
  }

  void _resetLive() {
    _signing = false;
    _pre.clear();
    _utt.clear();
    _upSince = 0;
    liveState = LiveState.waiting;
  }

  // ---------------------------------------------------------------------------------------------------------------------------- frames
  double _msEma = 0;

  /// Upload routing (prompt §9 phase 4, "adaptive"): the phone reads a gallery video itself unless it is clearly slower at it than the server
  /// (the server's own MediaPipe on the test clips: 52–66 ms per frame, plus the upload of the video). Measured per phone, remembered.
  static const serverMsPerFrame = 80.0;
  bool get uploadOnPhone => !s.uploadOnServer && (s.edgeMsPerFrame == 0 || s.edgeMsPerFrame <= serverMsPerFrame);

  void _remember(double ms) {
    if (ms <= 0) return;
    _msEma = _msEma == 0 ? ms : 0.95 * _msEma + 0.05 * ms;
  }

  void _saveSpeed() {
    if (_msEma > 0) _st.update((x) => x.edgeMsPerFrame = double.parse(_msEma.toStringAsFixed(1)));
  }

  int _gpuFrames = 0;
  double _lastNotify = 0;
  /// The overlay repaints on every frame through this; the rest of the screen at most 4× a second or when something it shows changes
  /// (on the web build the page shares one thread with MediaPipe: rebuilding the whole screen per frame cost frames).
  final ValueNotifier<LmFrame?> frameListenable = ValueNotifier(null);

  void _onFrame(EdgeFrame e) {
    final f = e.frame;
    frame = f;
    frameListenable.value = f;
    if (_st.settings.gpuTrialPending && e.delegate.startsWith('GPU') && ++_gpuFrames >= 10) {
      _st.settings.gpuTrialAt = 0;                 // the GPU ran: trial confirmed
      _st.saveNow();
    }
    final before = (status, liveState, liveNote, handsLost, framingClose, noBody, error, expression, liveWords, progress);
    _remember(e.ms);
    final t = f.t;
    width = e.width;
    height = e.height;
    fps = e.fps;
    frameMs = e.ms;
    delegate = e.delegate;
    final c = e.crop;
    if (c != null) {
      _crops.add(c);
      while (_crops.isNotEmpty && t - _crops.first.t > 70000) {
        _crops.removeFirst();
      }
      _pending.add(c);
      _flushFace();
    } else if (f.face.isEmpty) {
      expression = null;
    }
    // framing hint: > 60 % of the last 2 s of hands bigger than the model ever saw → "too close" (a hint only)
    final r = Rules.handScale(f, width, height);
    if (r.isNotEmpty) _scale.add((t, r.reduce((a, b) => a > b ? a : b) > Rules.framingP99));
    while (_scale.isNotEmpty && t - _scale.first.$1 > 2000) {
      _scale.removeFirst();
    }
    framingClose = _scale.length >= 10 && _scale.where((x) => x.$2).length / _scale.length > 0.6;
    if (f.pose.length == 33 || _lastBody == 0) _lastBody = t;
    noBody = t - _lastBody > 1500;

    final up = Rules.handsUp(f);
    if (!up && f.bs.length >= 52 && status != EngineStatus.recording) {
      _rest.add(f.bs);
      if (_rest.length > _baselineFrames) _rest.removeAt(0);
    }
    if (status == EngineStatus.recording) {
      _rec.add(f);
      nFrames = _rec.length;
    }
    if (mode == EngineMode.live && (status == EngineStatus.camera || status == EngineStatus.processing)) _live(f, up);
    final changed = before != (status, liveState, liveNote, handsLost, framingClose, noBody, error, expression, liveWords, progress);
    if (changed || _now - _lastNotify > 250) {
      _lastNotify = _now;
      notifyListeners();
    }
  }

  void _live(LmFrame f, bool up) {
    final t = f.t;
    if (!_signing) {
      _pre.add(f);
      while (_pre.isNotEmpty && t - _pre.first.t > rules.preroll) {
        _pre.removeAt(0);
      }
      if (Rules.handsRaised(f)) {
        if (_upSince == 0) _upSince = t;
      } else {
        _upSince = 0;
      }
      if (_upSince != 0 && t - _upSince >= _upMs) {
        _signing = true;
        _utt
          ..clear()
          ..addAll(_pre);
        _start = t;
        _lastUp = t;
        _lastUpWall = _now;
        _lastReal = t;
        liveState = LiveState.signing;
        liveNote = '';
        _row = {'mode': 'live', 'startFrame': t};
        _lat('signStart');
        if (s.liveWords) {
          _ws?.close();
          late final LiveSocket ws;
          ws = api.openLive(width, height, s, (w) {
            if (identical(_ws, ws)) {
              liveWords = w;
              notifyListeners();
            }
          });
          _ws = ws;
          liveWords = LiveWords(const [], const [], false);
          for (final x in _utt) {
            ws.add(x);
          }
        }
      }
      return;
    }
    _utt.add(f);
    _ws?.add(f);
    _handHist.add(f.lh.length == 21 || f.rh.length == 21);
    if (_handHist.length > 12) _handHist.removeAt(0);
    handsLost = _handHist.length >= 8 && _handHist.where((x) => x).length < 2;
    final real = Rules.handsUpReal(f);
    if (real) _lastReal = t;
    final upEff = rules.wristGrace > 0 ? (real || (up && t - _lastReal <= rules.wristGrace)) : up;
    if (upEff) {
      _lastUp = t;
      _lastUpWall = _now;
      if (_spec != null) _dropSpec();
    } else if (s.earlyRequest && _spec == null && t - _lastUp >= (_specAfterMs > rules.tail ? _specAfterMs : rules.tail) && t - _start < _maxMs) {
      _startSpec(List.of(_utt), _lastUp);
    }
    if (t - _lastUp >= s.endMs || t - _start >= _maxMs) {
      var frames = _utt.where((x) => x.t <= _lastUp + rules.tail).toList();
      if (rules.capCut && t - _start >= _maxMs && t - _lastUp < s.endMs) {
        var best = 0, cur = 0;
        var cutT = -1.0;
        for (final x in _utt) {
          if (x.t < t - 5000) continue;
          cur = Rules.handsUp(x) ? 0 : cur + 1;
          if (cur > best) {
            best = cur;
            cutT = x.t;
          }
        }
        if (cutT > 0) frames = _utt.where((x) => x.t <= cutT).toList();
      }
      final spec = _spec;
      _spec = null;
      final baseNow = Rules.median(_rest);
      final early = spec != null && spec.lastUp == _lastUp && !spec.aborted && Rules.sameBaseline(spec.baseline, baseNow) && spec.n == frames.length &&
              spec.tLast == (frames.isEmpty ? 0 : frames.last.t)
          ? spec.result
          : null;
      if (spec != null && early == null) spec.abort();
      _lat('handsDown', _lastUpWall);
      _lat('end');
      if (early != null) _lat('endUsesEarly');
      _signing = false;
      _pre.clear();
      _utt.clear();
      _upSince = 0;
      liveState = LiveState.processing;
      _ws?.end();
      _send(frames, live: true, early: early).whenComplete(() {
        liveState = _signing ? LiveState.signing : LiveState.waiting;
        notifyListeners();
      });
    }
  }

  // ---------------------------------------------------------------------------------------------------------------------------- face overlay
  void _flushFace() {
    final f = face;
    if (_faceBusy || _pending.isEmpty || f == null) return;
    _faceBusy = true;
    final batch = _pending.take(12).toList();
    _pending.removeRange(0, batch.length);
    api.faceLive(batch, _faceState, f).then((j) {
      if (j == null || j['ok'] != true || j['smoothed'] is! Map) return;
      _faceState = j['state'];
      final sm = j['smoothed'] as Map;
      expression = '${sm['expression']}';
      expressionConf = (sm['confidence'] as num?)?.toDouble() ?? 0;
      _faceFresh = DateTime.now();
    }).whenComplete(() {
      _faceBusy = false;
      if (DateTime.now().difference(_faceFresh).inMilliseconds > 2500) expression = null;
    });
  }

  List<FaceCrop> _takeCrops(List<LmFrame> frames) {
    if (frames.isEmpty) return const [];
    final t0 = frames.first.t, t1 = frames.last.t;
    return _crops.where((c) => c.t >= t0 - 100 && c.t <= t1 + 100).toList();
  }

  // ---------------------------------------------------------------------------------------------------------------------------- start–stop
  void startRec() {
    _rec.clear();
    nFrames = 0;
    error = '';
    status = EngineStatus.recording;
    _row = {'mode': 'manual'};
    _lat('recStart');
    if (s.autoSpeak) api.warmVoice();
    notifyListeners();
  }

  Future<void> stopRec() async {
    if (status != EngineStatus.recording) return;
    _lat('stop');
    final frames = List.of(_rec);
    status = EngineStatus.processing;
    notifyListeners();
    await _send(frames, live: false);
    if (status == EngineStatus.processing) status = texture != null ? EngineStatus.camera : EngineStatus.idle;
    notifyListeners();
  }

  // ---------------------------------------------------------------------------------------------------------------------------- upload
  /// Upload mode: the phone extracts the landmarks of [path] (the server's sampling) and sends them → progress ("extract" 0–0.6, then the
  /// server's stages), then the result (also kept in [last] and the history).
  /// [serverRead] (default): read the file the way the server's video path does (hand recovery on); false = the camera path's rules.
  Stream<Object> translateFile(String path, {String source = 'gallery', bool serverRead = true}) {
    final out = StreamController<Object>();
    () async {
      StreamSubscription<Map<Object?, Object?>>? sub;
      try {
        await loadInfo();
        _row = {'mode': 'upload', 'file': path.split('/').last};
        _lat('fileStart');
        out.add(const Progress('extract', 0.02));
        sub = Edge.events.where((e) => e['type'] == 'progress').listen((e) => out.add(Progress('extract', 0.6 * ((e['p'] as num?)?.toDouble() ?? 0))));
        final f = face;
        final ex = await Edge.extractFile(path, faceScale: f?.scale ?? 1.22, faceShift: f?.shiftUp ?? 0.16, delegate: s.effectiveDelegate, serverRead: serverRead);
        await sub.cancel();
        sub = null;
        _lat('extracted');
        _row?['extract_ms'] = ex.ms;
        _row?['n_frames'] = ex.frames.length;
        if (ex.frames.isNotEmpty) {
          _msEma = 0;
          _remember(ex.mpMs / ex.frames.length);
          _saveSpeed();
        }
        lastFile = ex;
        final why = Rules.check(ex.frames, live: false);
        if (why.isNotEmpty) throw ApiError(why, retry: false);
        await for (final m in api.translateFrames(ex.frames, ex.width, ex.height, s, crops: ex.crops, face: face, source: source, onStats: _stats)) {
          if (m is Progress) out.add(Progress(m.stage, m.stage == 'upload' ? 0.62 : 0.6 + 0.4 * m.p));
          if (m is TranslateResult) {
            _lat('result');
            final r = m;
            final row = _row;
            last = r;
            if (row != null) {
              row['server_total_ms'] = r.totalMs;
              row['words'] = r.signs.map((x) => x.word).join(' ');
              timings.add(row);
              _row = null;
              debugPrint('[timing] ${jsonEncode(row)}');
            }
            out.add(r);
          }
        }
      } on PlatformException catch (e) {
        out.addError(ApiError(e.code == 'cancelled' ? 'ยกเลิกแล้ว' : 'อ่านวิดีโอบนเครื่องไม่ได้ (${e.message}) — ลองเปิด “ให้เซิร์ฟเวอร์แยกจุด” ในการตั้งค่า',
            retry: e.code != 'cancelled'));
      } catch (e) {
        out.addError(e);
      } finally {
        await sub?.cancel();
        await out.close();
      }
    }();
    return out.stream;
  }

  EdgeFile? lastFile;

  // ---------------------------------------------------------------------------------------------------------------------------- requests
  void _stats(RequestStats st) {
    _row?['json_kB'] = (st.jsonBytes / 1000).round();
    _row?['sent_kB'] = (st.sentBytes / 1000).round();
    _row?['encode_ms'] = st.encodeMs.round();
  }

  Stream<Object> _request(List<LmFrame> frames, {bool live = false, Future<void>? abort}) {
    final dur = Rules.durMs(frames);
    return api.translateFrames(frames, width, height, s,
        faceBaseline: Rules.median(_rest),
        crops: _takeCrops(frames),
        face: face,
        source: live ? 'live' : 'camera',
        perf: live ? {'perf_mode': 'default', 'client_fps': dur > 0 ? (frames.length - 1) * 1000 / dur : null, 'face_every': 3} : null,
        abort: abort,
        onStats: _stats);
  }

  Future<TranslateResult> _collect(Stream<Object> st, {bool showProgress = true}) async {
    TranslateResult? r;
    await for (final m in st) {
      if (m is Progress && showProgress) {
        progress = m;
        notifyListeners();
      }
      if (m is TranslateResult) r = m;
    }
    if (r == null) throw const ApiError('ไม่ได้ผลลัพธ์');
    return r;
  }

  /// The live request sent early: exactly the frames / options the end of the sentence would send (see _specAfterMs).
  void _startSpec(List<LmFrame> utt, double lastUp) {
    final frames = utt.where((x) => x.t <= lastUp + rules.tail).toList();
    if (Rules.check(frames, live: true).isNotEmpty) return;
    final abort = Completer<void>();
    final sp = _Spec(lastUp, Rules.median(_rest), abort, frames.length, frames.isEmpty ? 0 : frames.last.t);
    sp.result = _collect(_request(frames, live: true, abort: abort.future), showProgress: false);
    sp.result!.ignore();
    _spec = sp;
    _ws?.pause(); // hands are down: the stream has nothing new to read, it would only compete for the server's CPU
    _lat('specStart');
    if (s.autoSpeak) api.warmVoice();
    sp.result!.then((r) {
      _lat('specDone');
      if (sp.aborted || !s.autoSpeak) return;
      final text = r.spokenText(s.minP);
      if (!TranslateResult.sayable(text)) return;
      final key = jsonEncode([text, s.voice, r.speakEmotion, r.speakIntensity]);
      final p = api.speak(text, voice: s.voice, emotion: r.speakEmotion, intensity: r.speakIntensity);
      p.ignore();
      _prefetch = (key, p); // the same audio request say() would send — only earlier
    }).ignore();
  }

  void _dropSpec() {
    final sp = _spec;
    if (sp == null) return;
    _ws?.resume();
    sp.abort();
    _spec = null;
  }

  Future<void> _send(List<LmFrame> frames, {required bool live, Future<TranslateResult>? early}) async {
    final why = Rules.check(frames, live: live);
    if (why.isNotEmpty) {
      if (live) {
        liveNote = why;
        _ws?.close();
        _ws = null;
        liveWords = null;
      } else {
        error = why;
      }
      notifyListeners();
      return;
    }
    error = '';
    liveNote = '';
    try {
      TranslateResult? r;
      if (early != null) {
        progress = const Progress('spotting', 0.5);
        notifyListeners();
        try {
          r = await early;
        } catch (_) {
          r = null;
        }
      }
      _lat('requestSent');
      r ??= await _collect(_request(frames, live: live));
      _lat('result');
      _finish(r);
      await _say(r);
    } catch (e) {
      error = 'ประมวลผลไม่สำเร็จ: $e';
    } finally {
      progress = null;
      notifyListeners();
    }
  }

  void _finish(TranslateResult r) {
    last = r;
    if (!_signing) {
      _ws?.close();
      _ws = null;
      liveWords = null;
    }
    _st.addResult(r);
    onResult?.call(r);
    final row = _row;
    if (row != null) {
      row['server_total_ms'] = r.totalMs;
      row['words'] = r.signs.map((x) => x.word).join(' ');
      timings.add(row);
      _row = null;
      debugPrint('[timing] ${jsonEncode(row)}');
    }
    notifyListeners();
  }

  Future<void> _say(TranslateResult r) async {
    if (!s.autoSpeak) return;
    final text = r.spokenText(s.minP);
    if (!TranslateResult.sayable(text)) return;
    speaking = text;
    notifyListeners();
    final row = timings.isNotEmpty ? timings.last : null;
    try {
      final key = jsonEncode([text, s.voice, r.speakEmotion, r.speakIntensity]);
      final pf = _prefetch;
      _prefetch = null;
      final Uint8List wav;
      if (r.audioWavB64 != null && r.audioWavB64!.isNotEmpty) {
        wav = base64Decode(r.audioWavB64!);
      } else if (pf != null && pf.$1 == key) {
        wav = await pf.$2.catchError((_) => api.speak(text, voice: s.voice, emotion: r.speakEmotion, intensity: r.speakIntensity));
      } else {
        wav = await api.speak(text, voice: s.voice, emotion: r.speakEmotion, intensity: r.speakIntensity);
      }
      final t = _now;
      row?['audioStart'] = double.parse(t.toStringAsFixed(1));
      debugPrint('[lat] audioStart ${t.round()}');
      await Voice.instance.play(wav);
    } catch (e) {
      error = 'เล่นเสียงไม่ได้ ($e)';
    } finally {
      speaking = '';
      notifyListeners();
    }
  }

  /// Frame clock of the native side = the camera's own clock (ms); the engine's marks use its own stopwatch. Benchmarks combine both.
  double get now => _now;

  @override
  void dispose() {
    close();
    super.dispose();
  }
}

class _Spec {
  _Spec(this.lastUp, this.baseline, this._abort, this.n, this.tLast);
  final double lastUp;
  final List<double>? baseline;
  final Completer<void> _abort;
  final int n;
  final double tLast;
  Future<TranslateResult>? result;
  bool aborted = false;
  void abort() {
    aborted = true;
    if (!_abort.isCompleted) _abort.complete();
  }
}

/// Crash guard for the GPU (see AppSettings.recoverFromCrashedTrial): written to disk before MediaPipe may start on the GPU.
Future<void> beginGpuTrial(AppState st) async {
  final s = st.settings;
  if (s.effectiveDelegate == 'cpu' || s.gpuTrialPending) return;
  s.gpuTrialAt = DateTime.now().millisecondsSinceEpoch;
  await st.saveNow();
}
