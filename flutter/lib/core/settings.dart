import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api.dart';
import 'config.dart';
import 'models.dart';

/// The user's options (the web's Settings sheet, same meanings and defaults) — kept on the device.
class AppSettings {
  /// The delegate actually asked of the phone: "auto" skips the (slow, failing) GPU test for 30 days after it failed here — the web's
  /// remembered hardware profile (webapp/web/lib/mpProfile.ts) for the phone.
  String get effectiveDelegate =>
      edgeDelegate == 'auto' && gpuFailedAt > 0 && DateTime.now().millisecondsSinceEpoch - gpuFailedAt < 30 * 86400000 ? 'cpu' : edgeDelegate;

  /// Record the delegate "auto" ended with (CPU = the GPU test failed).
  void noteDelegate(String got) {
    if (edgeDelegate != 'auto' || got.isEmpty) return;
    final cpu = got.startsWith('CPU');
    gpuFailedAt = cpu && effectiveDelegate == 'auto' ? DateTime.now().millisecondsSinceEpoch : (cpu ? gpuFailedAt : 0);
    if (cpu) gpuTrialAt = 0;                       // nothing on the GPU: no trial to confirm
  }

  /// Crash guard for the GPU (Android app and the browser build alike): set just before MediaPipe is started on the GPU, cleared once a
  /// few frames ran. Still set at the next start = the app / page was killed meanwhile (out of memory: iPhone Safari reloaded the page,
  /// 2026-12-03) → the GPU is skipped for 30 days instead of crashing in a loop. Settings → MediaPipe "GPU" overrides it.
  bool get gpuTrialPending => gpuTrialAt > 0;
  void recoverFromCrashedTrial() {
    if (gpuTrialAt > 0) {
      gpuFailedAt = gpuTrialAt;
      gpuTrialAt = 0;
    }
  }

  AppSettings({
    required this.serverUrl,
    this.voice = 'male',
    this.minP = 0.8,
    this.autoSpeak = true,
    this.vocab = 'conversation',
    this.llm = true,
    this.alphabet = 'en',
    this.faceQuestion = false,
    this.frontCamera = true,
    this.maxSeconds = 12,
    this.countdown = true,
    this.endMs = 1500,
    this.liveWords = true,
    this.earlyRequest = true,
    this.edgeDelegate = 'auto',
    this.edgeMaxFps = 0,
    this.uploadOnServer = false,
    this.cameraMode = 'live',
    this.edgeMsPerFrame = 0,
    this.gpuFailedAt = 0,
    this.gpuTrialAt = 0,
  });

  String serverUrl;
  String voice; // male | female
  double minP; // 0 | 0.5 | 0.8 — word filter: shown (and spoken) when accepted or P(correct) ≥ it
  bool autoSpeak; // say the result as soon as it arrives
  String vocab; // conversation | full
  bool llm; // the sentence layer (LLM when the server has a key, rules otherwise)
  String alphabet; // en | th | both | off — fingerspelled letters
  bool faceQuestion; // experimental: furrowed brows → yes/no question
  bool frontCamera; // which camera opens first
  int maxSeconds; // recording limit
  bool countdown; // 3-2-1 before recording
  // mobile v2 (on-device MediaPipe; the web's live engine)
  int endMs; // live: hands down this long → the sentence is complete (web: 900 / 1500 / 2500)
  bool liveWords; // live: words appear while signing (WS /v1/live)
  bool earlyRequest; // live: the same request is sent as soon as its frames are known (same answer, sooner)
  String edgeDelegate; // auto | gpu | cpu — where MediaPipe runs on the phone (auto: GPU when it works, else CPU)
  int edgeMaxFps; // 0 = as fast as the phone reads (the web's behaviour); else a cap (experiments)
  bool uploadOnServer; // upload: let the server read the video (the old path) instead of the phone
  String cameraMode; // live | manual — the camera screen opens in this mode
  int gpuTrialAt; // see recoverFromCrashedTrial
  int gpuFailedAt; // ms since epoch when "auto" found no working GPU set-up on this phone (0 = never): auto skips the GPU test for 30 days
  double edgeMsPerFrame; // this phone's measured MediaPipe time per frame (smoothed; 0 = not measured yet) — upload routing

  Map<String, Object> toJson() => {
        'serverUrl': serverUrl, 'voice': voice, 'minP': minP, 'autoSpeak': autoSpeak, 'vocab': vocab, 'llm': llm, 'alphabet': alphabet,
        'faceQuestion': faceQuestion, 'frontCamera': frontCamera, 'maxSeconds': maxSeconds, 'countdown': countdown,
        'endMs': endMs, 'liveWords': liveWords, 'earlyRequest': earlyRequest, 'edgeDelegate': edgeDelegate, 'edgeMaxFps': edgeMaxFps,
        'uploadOnServer': uploadOnServer, 'cameraMode': cameraMode, 'edgeMsPerFrame': edgeMsPerFrame, 'gpuFailedAt': gpuFailedAt, 'gpuTrialAt': gpuTrialAt,
      };

  static AppSettings fromJson(Map<String, dynamic> j) {
    T pick<T>(String k, T or, [List<T>? allowed]) {
      final v = j[k];
      if (v is T && (allowed == null || allowed.contains(v))) return v;
      return or;
    }

    final d = AppSettings(serverUrl: AppConfig.defaultServer());
    final mp = j['minP'] is num ? (j['minP'] as num).toDouble() : d.minP;
    return AppSettings(
      serverUrl: pick<String>('serverUrl', d.serverUrl).isEmpty ? d.serverUrl : pick<String>('serverUrl', d.serverUrl),
      voice: pick<String>('voice', d.voice, ['male', 'female']),
      minP: const [0.0, 0.5, 0.8].contains(mp) ? mp : d.minP,
      autoSpeak: pick<bool>('autoSpeak', d.autoSpeak),
      vocab: pick<String>('vocab', d.vocab, ['conversation', 'full']),
      llm: pick<bool>('llm', d.llm),
      alphabet: pick<String>('alphabet', d.alphabet, ['en', 'th', 'both', 'off']),
      faceQuestion: pick<bool>('faceQuestion', d.faceQuestion),
      frontCamera: pick<bool>('frontCamera', d.frontCamera),
      maxSeconds: (j['maxSeconds'] is int) ? (j['maxSeconds'] as int).clamp(3, AppConfig.maxClipSeconds) : d.maxSeconds,
      countdown: pick<bool>('countdown', d.countdown),
      endMs: pick<int>('endMs', d.endMs, [900, 1500, 2500]),
      liveWords: pick<bool>('liveWords', d.liveWords),
      earlyRequest: pick<bool>('earlyRequest', d.earlyRequest),
      edgeDelegate: pick<String>('edgeDelegate', d.edgeDelegate, ['auto', 'gpu', 'cpu']),
      edgeMaxFps: pick<int>('edgeMaxFps', d.edgeMaxFps, [0, 10, 15, 20, 25, 30]),
      uploadOnServer: pick<bool>('uploadOnServer', d.uploadOnServer),
      cameraMode: pick<String>('cameraMode', d.cameraMode, ['live', 'manual']),
      edgeMsPerFrame: j['edgeMsPerFrame'] is num ? (j['edgeMsPerFrame'] as num).toDouble() : 0,
      gpuFailedAt: j['gpuFailedAt'] is int ? j['gpuFailedAt'] as int : 0,
      gpuTrialAt: j['gpuTrialAt'] is int ? j['gpuTrialAt'] as int : 0,
    );
  }
}

/// App-wide state: settings, the server client, the result history. One instance (see AppScope).
class AppState extends ChangeNotifier {
  AppState._(this._prefs, this.settings) : api = ThaiSlmApi(settings.serverUrl);

  static const _kSettings = 'thaislm.settings.v1';
  static const _kHistory = 'thaislm.history.v1';
  static const int historyMax = 40;

  final SharedPreferences? _prefs;
  AppSettings settings;
  ThaiSlmApi api;
  ServerStatus? status;
  bool checking = false;
  final List<TranslateResult> history = [];

  static Future<AppState> load() async {
    SharedPreferences? p;
    try {
      p = await SharedPreferences.getInstance();
    } catch (_) {
      p = null; // storage blocked (private window): the app still works, nothing is remembered
    }
    AppSettings s;
    try {
      final raw = p?.getString(_kSettings);
      s = raw == null ? AppSettings(serverUrl: AppConfig.defaultServer()) : AppSettings.fromJson((jsonDecode(raw) as Map).cast<String, dynamic>());
    } catch (_) {
      s = AppSettings(serverUrl: AppConfig.defaultServer());
    }
    if (s.gpuTrialPending) {                       // the last GPU start never confirmed: it was killed → CPU from now on (30 days)
      s.recoverFromCrashedTrial();
      try {
        await p?.setString(_kSettings, jsonEncode(s.toJson()));
      } catch (_) {}
    }
    final st = AppState._(p, s);
    try {
      final h = p?.getString(_kHistory);
      if (h != null) {
        for (final e in jsonDecode(h) as List) {
          final r = TranslateResult.fromStored(e);
          if (r != null) st.history.add(r);
        }
      }
    } catch (_) {}
    return st;
  }

  /// Saves at once and waits (the crash guard must be on disk before MediaPipe starts on the GPU).
  Future<void> saveNow() async {
    try {
      await _prefs?.setString(_kSettings, jsonEncode(settings.toJson()));
    } catch (_) {}
  }

  void update(void Function(AppSettings s) change) {
    final before = settings.serverUrl;
    change(settings);
    settings.serverUrl = AppConfig.normalize(settings.serverUrl);
    if (settings.serverUrl.isEmpty) settings.serverUrl = AppConfig.defaultServer();
    if (settings.serverUrl != before) {
      api.close();
      api = ThaiSlmApi(settings.serverUrl);
      status = null;
      refreshStatus();
    }
    _prefs?.setString(_kSettings, jsonEncode(settings.toJson())).ignore();
    notifyListeners();
  }

  Future<void> refreshStatus() async {
    if (checking) return;
    checking = true;
    notifyListeners();
    final a = api;
    final s = await a.status();
    if (identical(a, api)) status = s;
    checking = false;
    notifyListeners();
  }

  void addResult(TranslateResult r) {
    history.insert(0, r);
    if (history.length > historyMax) history.removeRange(historyMax, history.length);
    _saveHistory();
    notifyListeners();
  }

  void removeResult(TranslateResult r) {
    history.remove(r);
    _saveHistory();
    notifyListeners();
  }

  void clearHistory() {
    history.clear();
    _saveHistory();
    notifyListeners();
  }

  void _saveHistory() {
    try {
      _prefs?.setString(_kHistory, jsonEncode(history.map((e) => e.toStoredJson()).toList())).ignore();
    } catch (e) {
      debugPrint('history not saved: $e');
    }
  }
}
