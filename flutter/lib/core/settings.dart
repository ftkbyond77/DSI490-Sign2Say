import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api.dart';
import 'config.dart';
import 'models.dart';

/// The user's options (the web's Settings sheet, same meanings and defaults) — kept on the device.
class AppSettings {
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

  Map<String, Object> toJson() => {
        'serverUrl': serverUrl, 'voice': voice, 'minP': minP, 'autoSpeak': autoSpeak, 'vocab': vocab, 'llm': llm, 'alphabet': alphabet,
        'faceQuestion': faceQuestion, 'frontCamera': frontCamera, 'maxSeconds': maxSeconds, 'countdown': countdown,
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
