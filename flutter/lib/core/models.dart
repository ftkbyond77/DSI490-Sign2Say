/// The sign → text result, as the server returns it (webapp/api/app.py `_public`), and the display rules the web uses
/// (webapp/web/lib/shown.ts): the app shows exactly what the web would show for the same result and filter.
library;

double _d(Object? v, [double or = 0]) => v is num ? v.toDouble() : or;
String? _s(Object? v) => v is String ? v : null;
Map<String, dynamic> _m(Object? v) => v is Map ? v.cast<String, dynamic>() : const {};

class Segment {
  Segment.fromJson(Map<String, dynamic> j)
      : t0 = _d(j['t0']),
        t1 = _d(j['t1']),
        status = _s(j['status']) ?? 'unknown',
        word = _s(j['word']) ?? '',
        p = _d(j['p']),
        kind = _s(j['kind']) ?? 'sign',
        candidates = (j['candidates'] is List) ? (j['candidates'] as List).whereType<String>().toList() : const [];

  final double t0, t1, p;
  final String status, word, kind;
  final List<String> candidates;

  bool get isSign => status != 'transition';
  bool get accepted => status == 'accepted';

  /// The word filter (Settings → filter): shown when accepted, or when P(correct) reaches the threshold (0 = every reading).
  bool shows(double minP) => accepted || p >= minP;
}

class ShownText {
  const ShownText(this.text, this.tentative);
  final String text;
  final bool tentative;
}

class TranslateResult {
  TranslateResult.fromJson(Map<String, dynamic> j, {DateTime? at, String? source})
      : raw = j,
        at = at ?? DateTime.now(),
        source = source ?? 'camera',
        title = _s(j['title']),
        durationS = _d(j['duration_s']),
        sentence = _s(j['sentence']) ?? '',
        segments = (j['segments'] is List) ? (j['segments'] as List).whereType<Map>().map((e) => Segment.fromJson(e.cast<String, dynamic>())).toList() : [],
        language = _m(j['language']),
        face = _m(j['face']),
        faceFer = _m(j['face_fer']),
        timings = _m(j['timings_ms']),
        vocab = _s(j['vocab']) ?? '',
        model = _s(j['model']) ?? '',
        mirrored = j['mirrored_to_right_hand'] == true,
        audioWavB64 = _s(j['audio_wav_b64']),
        speakText = _s(j['speak_text']),
        speakEmotion = _s(j['speak_emotion']),
        speakIntensity = j['speak_intensity'] is num ? (j['speak_intensity'] as num).toDouble() : null;

  final Map<String, dynamic> raw;
  final DateTime at;
  final String source;
  final String? title;
  final double durationS;
  final String sentence;
  final List<Segment> segments;
  final Map<String, dynamic> language, face, faceFer, timings;
  final String vocab, model;
  final bool mirrored;
  final String? audioWavB64, speakText, speakEmotion;
  final double? speakIntensity;

  List<Segment> get signs => segments.where((s) => s.isSign).toList();
  double get totalMs => _d(timings['total_ms']);
  String? get provider => _s(language['provider']);

  /// web/lib/shown.ts shownText: the confident sentence, else the tentative reading; when the filter lets through words the server did
  /// not accept, the words themselves (tentative), [?] for the ones still below the threshold.
  ShownText shown(double minP) {
    final s = signs;
    if (s.any((x) => !x.accepted && x.shows(minP))) {
      return ShownText(s.map((x) => x.shows(minP) ? x.word : '[?]').join(' '), true);
    }
    final sent = sentence;
    return ShownText(sent.isNotEmpty ? sent : (_s(language['tentative_sentence_th']) ?? ''), sent.isEmpty);
  }

  static bool sayable(String text) => text.replaceAll('[?]', '').replaceAll('…', '').trim().isNotEmpty;

  /// What the voice says (web: the result's speak_text, or the shown text with [?] as a pause "…").
  String spokenText(double minP) {
    final t = speakText;
    if (t != null && sayable(t)) return t;
    return shown(minP).text.replaceAll('[?]', '…');
  }

  /// The face cues the web lists under a result (ResultCard / Words cues), in Thai.
  List<String> cues() {
    final out = <String>[];
    if (face['question_yesno'] == true) out.add(face['question_furrow'] == true ? 'คำถาม ไหม (ขมวดคิ้ว)' : 'คำถาม (คิ้วยก)');
    if (face['negation'] == true) out.add('ปฏิเสธ (ส่ายหัว)');
    if (face['affirmation'] == true) out.add('ยืนยัน (พยักหน้า)');
    final emo = _s(face['emotion']);
    if (emo != null && emo != 'neutral' && _s(face['emotion_th']) != null) out.add('อารมณ์: ${face['emotion_th']}');
    if (faceFer['ok'] == true) {
      final s = _m(faceFer['summary']);
      const th = {'neutral': 'เป็นกลาง', 'happy': 'มีความสุข', 'sad': 'เศร้า', 'angry': 'โกรธ', 'surprise': 'ประหลาดใจ', 'fear': 'กลัว', 'disgust': 'รังเกียจ'};
      const cls = {'neutral': 'Neutral', 'happy': 'Happy', 'sad': 'Sad', 'angry': 'Angry', 'surprise': 'Surprise', 'fear': 'Fear', 'disgust': 'Disgust'};
      final e = _s(s['expression']) ?? 'unknown';
      out.add(e == 'unknown' ? 'สีหน้า: Unknown · ไม่แน่ใจ' : 'สีหน้า: ${cls[e] ?? e} · ${th[e] ?? e} ${(_d(s['confidence']) * 100).round()}%');
    }
    return out;
  }

  /// A compact copy for the history (no audio, no per-sign embeddings).
  Map<String, dynamic> toStoredJson() {
    final j = Map<String, dynamic>.from(raw)..remove('audio_wav_b64');
    if (j['segments'] is List) {
      j['segments'] = [for (final s in j['segments'] as List) if (s is Map) (Map<String, dynamic>.from(s)..remove('emb')..remove('candidate_scores'))];
    }
    if (j['face_fer'] is Map) j['face_fer'] = Map<String, dynamic>.from(j['face_fer'] as Map)..remove('track')..remove('per_segment');
    return {'at': at.toIso8601String(), 'source': source, 'result': j};
  }

  static TranslateResult? fromStored(Object? v) {
    if (v is! Map || v['result'] is! Map) return null;
    return TranslateResult.fromJson((v['result'] as Map).cast<String, dynamic>(),
        at: DateTime.tryParse('${v['at']}'), source: v['source'] is String ? v['source'] as String : 'camera');
  }
}

/// Text → sign (reverse-api /api/translate): the sign units in signing order.
class SignUnit {
  SignUnit.fromJson(Map<String, dynamic> j)
      : gloss = _s(j['gloss']) ?? '',
        kind = _s(j['kind']) ?? 'sign',
        role = _s(j['role']),
        sourceWords = (j['source_words'] is List) ? (j['source_words'] as List).map((e) => '$e').toList() : const [],
        translation = _m(j['confidence'])['translation'] is num ? (_m(j['confidence'])['translation'] as num).toDouble() : null;

  final String gloss, kind;
  final String? role;
  final List<String> sourceWords;
  final double? translation;
}

class T2SResult {
  T2SResult.fromJson(Map<String, dynamic> j)
      : thai = _s(_m(j['ir'])['thai']) ?? '',
        units = (_m(j['ir'])['units'] is List)
            ? (_m(j['ir'])['units'] as List).whereType<Map>().map((e) => SignUnit.fromJson(e.cast<String, dynamic>())).toList()
            : [],
        warnings = (_m(j['ir'])['warnings'] is List) ? (_m(j['ir'])['warnings'] as List).map((e) => '$e').toList() : const [],
        coverage = _m(_m(j['ir'])['confidence'])['coverage'] is num ? (_m(_m(j['ir'])['confidence'])['coverage'] as num).toDouble() : null;

  final String thai;
  final List<SignUnit> units;
  final List<String> warnings;
  final double? coverage;
}
