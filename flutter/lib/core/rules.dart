import 'dart:math' as math;

import 'edge.dart';

/// The web's sign-engine rules (webapp/web/lib/holistic.ts + useSignEngine.ts), ported 1:1 so the phone cuts utterances exactly as the web
/// does: when a sentence starts (a real raised hand), when it ends (hands down for the end wait), what is too short to be a sign, the
/// resting face, the framing hint. Pure functions — tested in test/rules_test.dart against the same cases.
class Rules {
  Rules._();

  static double _sw(List<List<double>> pose) {
    final ls = pose[11], rs = pose[12];
    final d = math.sqrt(math.pow(ls[0] - rs[0], 2) + math.pow(ls[1] - rs[1], 2));
    return d == 0 ? 0.2 : d;
  }

  static double _midY(List<List<double>> pose) => (pose[11][1] + pose[12][1]) / 2;

  static double _meanY(List<List<double>> h) => h.fold<double>(0, (s, p) => s + p[1]) / 21;

  /// handsUp: a hand (21 points) above mid-shoulder + 1.5 shoulder widths, or a body wrist (visible) above + 1.3.
  static bool handsUp(LmFrame f) {
    if (f.pose.length < 17) return false;
    final sw = _sw(f.pose), midY = _midY(f.pose);
    bool up(List<List<double>> h) => h.length == 21 && _meanY(h) < midY + 1.5 * sw;
    bool wrist(int i) => f.pose[i][3] > 0.5 && f.pose[i][1] < midY + 1.3 * sw;
    return up(f.lh) || up(f.rh) || wrist(15) || wrist(16);
  }

  /// handsUpReal: only real 21-point hands count.
  static bool handsUpReal(LmFrame f) {
    if (f.pose.length < 17) return false;
    final sw = _sw(f.pose), midY = _midY(f.pose);
    bool up(List<List<double>> h) => h.length == 21 && _meanY(h) < midY + 1.5 * sw;
    return up(f.lh) || up(f.rh);
  }

  static const double raisedSw = 0.8;

  /// handsRaised: a real hand at signing height (mid-shoulder + 0.8 shoulder widths) — what starts a live utterance.
  static bool handsRaised(LmFrame f) {
    if (f.pose.length < 13) return false;
    final sw = _sw(f.pose), midY = _midY(f.pose);
    bool up(List<List<double>> h) => h.length == 21 && _meanY(h) < midY + raisedSw * sw;
    return up(f.lh) || up(f.rh);
  }

  static const double framingP99 = 0.71;

  /// Hand size / shoulder width (px) of each visible hand: > framingP99 = bigger than the sign model ever saw ("too close").
  static List<double> handScale(LmFrame f, int w, int h) {
    if (f.pose.length < 13 || f.pose[11][3] < 0.5 || f.pose[12][3] < 0.5) return const [];
    final sw = math.sqrt(math.pow((f.pose[11][0] - f.pose[12][0]) * w, 2) + math.pow((f.pose[11][1] - f.pose[12][1]) * h, 2));
    if (sw < 1) return const [];
    final out = <double>[];
    for (final hand in [f.lh, f.rh]) {
      if (hand.length != 21) continue;
      var x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      for (final p in hand) {
        x0 = math.min(x0, p[0]); x1 = math.max(x1, p[0]); y0 = math.min(y0, p[1]); y1 = math.max(y1, p[1]);
      }
      out.add(math.max((x1 - x0) * w, (y1 - y0) * h) / sw);
    }
    return out;
  }

  static double durMs(List<LmFrame> f) => f.length > 1 ? f.last.t - f.first.t : 0;

  static const int minSignMs = 600; // the model's shortest sign is 14 frames at 25 fps
  static const int liveMinMs = 1200; // live: a scratch / adjusting is shorter than a signed word with its hold
  static const int liveMinUpMs = 600; // … and the hands must have been up this long in total

  /// useSignEngine check(): "" when the frames can hold a sign, else the reason (Thai, shown to the user).
  static String check(List<LmFrame> frames, {required bool live}) {
    final ms = durMs(frames);
    final withHands = frames.where((f) => f.lh.isNotEmpty || f.rh.isNotEmpty).length;
    if (live) {
      var upMs = 0.0;
      for (var i = 1; i < frames.length; i++) {
        if (handsUp(frames[i])) upMs += frames[i].t - frames[i - 1].t;
      }
      return ms < liveMinMs || upMs < liveMinUpMs || withHands < 3 ? 'ข้ามการขยับสั้น ๆ (${(ms / 1000).toStringAsFixed(1)} วิ) — ไม่ใช่ท่าภาษามือ' : '';
    }
    if (frames.isEmpty) return 'ไม่ได้รับจุด landmark เลย — MediaPipe ยังไม่ทำงาน';
    if (ms < minSignMs) return 'บันทึกได้แค่ ${(ms / 1000).toStringAsFixed(1)} วินาที (${frames.length} เฟรม) — ทำท่าอย่างน้อย ${minSignMs / 1000} วินาที';
    if (withHands == 0) return 'ไม่เห็นมือในช่วงที่บันทึก — ยกมือให้อยู่ในกรอบกล้อง';
    return '';
  }

  /// Per-column median of the resting-face blendshape rows (the question cue's baseline), as the web (upper median for even counts).
  static List<double>? median(List<List<double>> rows) {
    if (rows.length < 10) return null;
    return [
      for (var j = 0; j < rows[0].length; j++) (rows.map((r) => r[j]).toList()..sort())[rows.length >> 1],
    ];
  }

  static bool sameBaseline(List<double>? a, List<double>? b) =>
      (a == null && b == null) || (a != null && b != null && a.length == b.length && [for (var i = 0; i < a.length; i++) (a[i] - b[i]).abs() <= 0.1].every((x) => x));
}

/// v12 live rules, shipped by the model (/v1/info "live"; null = the v10 rules) — the web's applyLiveRules.
class LiveRules {
  const LiveRules({this.preroll = 500, this.tail = 400, this.wristGrace = 0, this.capCut = false});
  factory LiveRules.fromJson(Object? j) {
    if (j is! Map) return const LiveRules();
    int i(String k, int or) => j[k] is num ? (j[k] as num).toInt() : or;
    return LiveRules(preroll: i('preroll_ms', 500), tail: i('tail_ms', 400), wristGrace: i('wrist_grace_ms', 0), capCut: j['cap_cut'] == true);
  }
  final int preroll, tail, wristGrace;
  final bool capCut;
}
