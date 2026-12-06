import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:thaislm_mobile/core/edge.dart';
import 'package:thaislm_mobile/core/rules.dart';

/// A frame with shoulders at y = 0.5 (width 0.2) and optional hands whose 21 points sit at height [lhY] / [rhY].
LmFrame frame(double t, {double? lhY, double? rhY, double wristVis = 0, double wristY = 0.9, List<double> bs = const []}) {
  final pose = List.generate(33, (i) => [0.5, 0.9, 0.0, 0.0]);
  pose[11] = [0.4, 0.5, 0, 1];
  pose[12] = [0.6, 0.5, 0, 1];
  pose[15] = [0.4, wristY, 0, wristVis];
  pose[16] = [0.6, wristY, 0, wristVis];
  List<List<double>> hand(double? y) => y == null ? const [] : List.generate(21, (_) => [0.5, y, 0.0]);
  return LmFrame(t, pose, hand(lhY), hand(rhY), const [], bs, null);
}

void main() {
  group('hands rules = webapp/web/lib/holistic.ts', () {
    test('handsRaised needs a real hand above mid-shoulder + 0.8 sw', () {
      expect(Rules.handsRaised(frame(0, rhY: 0.5 + 0.8 * 0.2 - 0.01)), isTrue);
      expect(Rules.handsRaised(frame(0, rhY: 0.5 + 0.8 * 0.2 + 0.01)), isFalse);
      expect(Rules.handsRaised(frame(0, wristVis: 1, wristY: 0.4)), isFalse); // the body's wrist never starts a sentence
    });
    test('handsUp: hand < mid + 1.5 sw, or a visible wrist < mid + 1.3 sw', () {
      expect(Rules.handsUp(frame(0, lhY: 0.79)), isTrue);
      expect(Rules.handsUp(frame(0, lhY: 0.81)), isFalse);
      expect(Rules.handsUp(frame(0, wristVis: 0.9, wristY: 0.75)), isTrue);
      expect(Rules.handsUp(frame(0, wristVis: 0.4, wristY: 0.75)), isFalse);
      expect(Rules.handsUpReal(frame(0, wristVis: 0.9, wristY: 0.75)), isFalse);
    });
    test('check(): live needs 1.2 s, 0.6 s of hands up and 3 frames with hands', () {
      final up = [for (var i = 0; i < 40; i++) frame(i * 40.0, rhY: 0.6)];
      expect(Rules.check(up, live: true), isEmpty);
      expect(Rules.check(up.sublist(0, 20), live: true), isNotEmpty); // 0.76 s
      final down = [for (var i = 0; i < 40; i++) frame(i * 40.0)];
      expect(Rules.check(down, live: true), isNotEmpty);
      expect(Rules.check(up.sublist(0, 10), live: false), isNotEmpty); // 0.36 s < 0.6 s
      expect(Rules.check(up.sublist(0, 20), live: false), isEmpty);
      expect(Rules.check(down, live: false), contains('ไม่เห็นมือ'));
    });
    test('median = upper median per column (web), null below 10 rows', () {
      expect(Rules.median([for (var i = 0; i < 9; i++) [i.toDouble()]]), isNull);
      expect(Rules.median([for (var i = 0; i < 10; i++) [i.toDouble(), 1]]), [5.0, 1.0]);
      expect(Rules.sameBaseline([0.1, 0.2], [0.2, 0.29]), isTrue);
      expect(Rules.sameBaseline([0.1], [0.25]), isFalse);
      expect(Rules.sameBaseline(null, null), isTrue);
    });
    test('live rules from /v1/info', () {
      final r = LiveRules.fromJson({'preroll_ms': 1500, 'tail_ms': 800, 'wrist_grace_ms': 800, 'cap_cut': true});
      expect([r.preroll, r.tail, r.wristGrace, r.capCut], [1500, 800, 800, true]);
      expect(LiveRules.fromJson(null).tail, 400);
    });
  });

  group('native frame vector → the web request JSON', () {
    test('layout, empty parts, r4 digits survive JSON, fl only when filled', () {
      final v = Float64List(454);
      v[0] = 1234; v[1] = 33; v[2] = 0; v[3] = 21; v[4] = 0; v[5] = 52; v[6] = 0; v[7] = 1;
      for (var i = 0; i < 132; i++) {
        v[8 + i] = 0.1234;
      }
      for (var i = 0; i < 63; i++) {
        v[8 + 132 + 63 + i] = 0.5678;
      }
      for (var i = 0; i < 52; i++) {
        v[8 + 132 + 63 + 63 + 136 + i] = 0.0001;
      }
      final f = LmFrame.fromVector(v);
      final j = f.toJson(1000);
      expect(j['t'], 234);
      expect((j['pose'] as List).length, 33);
      expect((j['lh'] as List), isEmpty);
      expect((j['rh'] as List).length, 21);
      expect(j['face'], isEmpty);
      expect((j['bs'] as List).length, 52);
      expect(j['fl'], [0, 1]);
      final s = jsonEncode(j);
      expect(s, contains('[0.1234,0.1234,0.1234,0.1234]'));
      expect(s, contains('0.5678'));
      v[7] = 0;
      expect(LmFrame.fromVector(v).toJson(0).containsKey('fl'), isFalse);
    });
  });
}
