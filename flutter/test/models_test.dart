import 'package:flutter_test/flutter_test.dart';
import 'package:thaislm_mobile/core/config.dart';
import 'package:thaislm_mobile/core/models.dart';
import 'package:thaislm_mobile/core/settings.dart';

Map<String, dynamic> seg(String status, String word, double p) =>
    {'t0': 0.0, 't1': 0.5, 'status': status, 'word': word, 'p': p, 'candidates': [word, 'x'], 'emb': 'AAAA'};

void main() {
  group('shown text = web/lib/shown.ts', () {
    test('all accepted → the sentence', () {
      final r = TranslateResult.fromJson({
        'sentence': 'ฉันรักเพื่อน',
        'duration_s': 2.0,
        'segments': [seg('accepted', 'ฉัน', .95), seg('transition', '', 0), seg('accepted', 'รัก', .9), seg('accepted', 'เพื่อน', .91)],
      });
      final s = r.shown(0.8);
      expect(s.text, 'ฉันรักเพื่อน');
      expect(s.tentative, isFalse);
      expect(r.signs.length, 3);
    });

    test('an unaccepted word above the filter → words with [?] (tentative)', () {
      final r = TranslateResult.fromJson({
        'sentence': '',
        'language': {'tentative_sentence_th': 'ฉัน กิน'},
        'segments': [seg('accepted', 'ฉัน', .95), seg('uncertain', 'กิน', .6), seg('unknown', 'ข้าว', .2)],
      });
      expect(r.shown(0.5).text, 'ฉัน กิน [?]');
      expect(r.shown(0.5).tentative, isTrue);
      expect(r.shown(0.0).text, 'ฉัน กิน ข้าว');
      // at 0.8 nothing unaccepted passes → the tentative sentence
      expect(r.shown(0.8).text, 'ฉัน กิน');
      expect(r.shown(0.8).tentative, isTrue);
      expect(r.spokenText(0.5), 'ฉัน กิน …');
    });

    test('server speak_text wins for the voice', () {
      final r = TranslateResult.fromJson({'sentence': 'สวัสดี', 'speak_text': 'สวัสดี', 'segments': [seg('accepted', 'สวัสดี', .99)]});
      expect(r.spokenText(.8), 'สวัสดี');
      expect(TranslateResult.sayable('[?] …'), isFalse);
    });

    test('history copy drops audio and embeddings and round-trips', () {
      final r = TranslateResult.fromJson({
        'sentence': 'ก',
        'audio_wav_b64': 'UklGR',
        'segments': [seg('accepted', 'ก', .9)],
        'face': {'question_yesno': true},
      });
      final j = r.toStoredJson();
      expect((j['result'] as Map).containsKey('audio_wav_b64'), isFalse);
      expect(((j['result'] as Map)['segments'] as List).first.containsKey('emb'), isFalse);
      final back = TranslateResult.fromStored(j)!;
      expect(back.sentence, 'ก');
      expect(back.cues(), contains('คำถาม (คิ้วยก)'));
    });

    test('malformed server values do not throw', () {
      final r = TranslateResult.fromJson({'segments': 'x', 'duration_s': 'bad', 'language': null});
      expect(r.signs, isEmpty);
      expect(r.shown(.8).text, '');
    });
  });

  group('settings', () {
    test('defaults and invalid values', () {
      final s = AppSettings.fromJson({'voice': 'robot', 'minP': 0.3, 'maxSeconds': 999, 'alphabet': 'th'});
      expect(s.voice, 'male');
      expect(s.minP, 0.8);
      expect(s.maxSeconds, AppConfig.maxClipSeconds);
      expect(s.alphabet, 'th');
      expect(AppSettings.fromJson(s.toJson()).alphabet, 'th');
    });

    test('server address normalisation', () {
      expect(AppConfig.normalize('example.com:8080/'), 'http://example.com:8080');
      expect(AppConfig.normalize(' https://a.b/// '), 'https://a.b');
    });
  });

  test('text → sign result parsing', () {
    final r = T2SResult.fromJson({
      'ir': {
        'thai': 'ฉันหิวข้าว',
        'units': [
          {'gloss': 'ฉัน', 'kind': 'sign', 'confidence': {'translation': 1.0}},
          {'gloss': 'หิว', 'kind': 'sign'},
        ],
        'confidence': {'coverage': 1.0},
      },
      'motion': {},
    });
    expect(r.units.map((u) => u.gloss), ['ฉัน', 'หิว']);
    expect(r.coverage, 1.0);
  });
}
