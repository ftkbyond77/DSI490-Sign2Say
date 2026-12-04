import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../core/edge.dart';

/// The camera overlay (Android app and the browser build alike), the website's look (webapp/web/lib/holistic.ts drawV2):
/// the shoulders + arms as soft lines, both hands in strong orange with white joints (bigger at the finger tips), the face as four corner marks
/// (brighter while a sentence is being signed) with the face model's reading above it ("สีหน้า · ยิ้ม 72%"). Painted once per analysed
/// frame, sized to the picture (lines scale with the video height, like the web).
class LandmarkOverlay extends StatelessWidget {
  const LandmarkOverlay({super.key, required this.frame, required this.active, this.expression, this.confidence = 0, this.mirrored = false});
  final LmFrame? frame;
  final bool active;
  final String? expression;
  final double confidence;
  final bool mirrored; // the picture is shown as a mirror: the text is drawn un-mirrored

  @override
  Widget build(BuildContext context) => ClipRect(              // points outside the picture (an elbow below it) stay outside, as on the web's canvas
        child: CustomPaint(
          painter: _Painter(frame, active, expression, confidence, mirrored),
          size: Size.infinite,
        ),
      );
}

const _hand = Color(0xFFF97316); // orange-500, full opacity (both hands)
const _handEdge = Color(0xFFEA580C); // orange-600 around the white joints
const _body = Color(0x73CCFBF1); // the web's V2.body
const _face = Color(0xE699F6E4); // V2.face
const _faceOn = Color(0xFF2DD4BF); // V2.faceOn (signing)

const _handEdges = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14],
  [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const _tips = {4, 8, 12, 16, 20};

/// What the face shows (webapp/web/lib/holistic.ts EMO_FACE): the label above the face box.
const faceLook = {
  'neutral': 'หน้าปกติ', 'happy': 'ยิ้ม', 'sad': 'มุมปากตก', 'angry': 'ขมวดคิ้ว', 'surprise': 'ตาโต ปากอ้า', 'fear': 'ตาเบิก', 'disgust': 'ย่นจมูก',
  'unknown': 'ยังอ่านสีหน้าไม่ชัด',
};

/// The face model's class names (shown next to the look: "ยิ้ม · Happy") — webapp/web/lib/holistic.ts EMO_CLASS.
const faceClassName = {
  'neutral': 'Neutral', 'happy': 'Happy', 'sad': 'Sad', 'angry': 'Angry', 'surprise': 'Surprise', 'fear': 'Fear', 'disgust': 'Disgust', 'unknown': 'Unknown',
};

/// Display only (the request keeps the real, missing hand): a fast hand is often a motion-blurred smear for a few frames that no detector
/// finds, so the last hand stays on screen up to [_holdMs] while its arm is seen, moved with the pose wrist and fading (the web's shownHand).
const _holdMs = 400.0;
final _held = <bool, (List<List<double>>, double, List<double>?)?>{true: null, false: null};
var _heldT = double.negativeInfinity;

(List<List<double>>, double)? _shownHand(LmFrame f, bool left) {
  if (f.t < _heldT) {                                                           // a new stream
    _held[true] = null;
    _held[false] = null;
  }
  _heldT = f.t;
  final hand = left ? f.lh : f.rh, wi = left ? 15 : 16;
  final wr = f.pose.length == 33 && f.pose[wi][3] > 0.5 ? f.pose[wi] : null;
  if (hand.length == 21) {
    _held[left] = (hand, f.t, wr);
    return (hand, 1.0);
  }
  final hd = _held[left];
  if (hd == null) return null;
  final age = f.t - hd.$2;
  if (age > _holdMs) {
    _held[left] = null;
    return null;
  }
  final w0 = hd.$3;
  if (wr == null || w0 == null || wr[1] > 1) return null;
  final dx = wr[0] - w0[0], dy = wr[1] - w0[1];                                  // follow the arm
  return ([for (final q in hd.$1) [q[0] + dx, q[1] + dy]], 0.85 * (1 - age / _holdMs) + 0.1);
}

class _Painter extends CustomPainter {
  _Painter(this.f, this.active, this.expression, this.confidence, this.mirrored);
  final LmFrame? f;
  final bool active;
  final String? expression;
  final double confidence;
  final bool mirrored;

  @override
  void paint(Canvas canvas, Size size) {
    final f = this.f;
    if (f == null) return;
    final w = size.width, h = size.height;
    final s = math.max(1.0, h / 480);
    Offset p(List<double> q) => Offset(q[0] * w, q[1] * h);
    final line = Paint()
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    final hands = [(_shownHand(f, true), 13, 15), (_shownHand(f, false), 14, 16)];
    // body: shoulders + arms only (shoulder→hip lines crossed the hands signing in front of the chest); a forearm ends at its hand's own
    // wrist when that hand is on its arm (the pose wrist is often off the hand) — the web's drawV2
    if (f.pose.length == 33) {
      final pp = f.pose;
      bool ok(int i) => pp[i][3] > 0.5;
      line
        ..color = _body
        ..strokeWidth = 2.5 * s;
      if (ok(11) && ok(12)) canvas.drawLine(p(pp[11]), p(pp[12]), line);
      for (final (hd, el, wi) in hands) {
        final sh = el - 2;
        if (ok(sh) && ok(el)) canvas.drawLine(p(pp[sh]), p(pp[el]), line);
        if (!ok(el)) continue;
        final fore = (p(pp[wi]) - p(pp[el])).distance;
        final List<double>? end = hd != null && (p(hd.$1[0]) - p(pp[wi])).distance < 0.6 * math.max(fore, 40 * s) ? hd.$1[0] : ok(wi) ? pp[wi] : null;
        if (end != null) canvas.drawLine(p(pp[el]), p(end), line);
      }
    }
    for (final (hd, _, _) in hands) {
      if (hd == null) continue;
      final hand = hd.$1, a = hd.$2;
      line
        ..color = _hand.withValues(alpha: a)
        ..strokeWidth = 3.6 * s;
      for (final e in _handEdges) {
        canvas.drawLine(p(hand[e[0]]), p(hand[e[1]]), line);
      }
      final fill = Paint()..color = Colors.white.withValues(alpha: a);
      final ring = Paint()
        ..style = PaintingStyle.stroke
        ..color = _handEdge.withValues(alpha: a)
        ..strokeWidth = 1.8 * s;
      for (var k = 0; k < 21; k++) {
        final r = (_tips.contains(k) ? 4.4 : 3.0) * s;
        canvas.drawCircle(p(hand[k]), r, fill);
        canvas.drawCircle(p(hand[k]), r, ring);
      }
    }
    if (f.face.length == 68) {
      var x0 = 1.0, y0 = 1.0, x1 = 0.0, y1 = 0.0;
      for (final q in f.face) {
        x0 = math.min(x0, q[0]); y0 = math.min(y0, q[1]); x1 = math.max(x1, q[0]); y1 = math.max(y1, q[1]);
      }
      final px = (x1 - x0) * 0.15, py = (y1 - y0) * 0.15;
      var bx = (x0 - px) * w, by = (y0 - py) * h, bw = (x1 - x0 + 2 * px) * w, bh = (y1 - y0 + 2 * py) * h;
      by -= bh * 0.12;
      bh *= 1.12;
      final col = active ? _faceOn : _face, c = math.min(bw, bh) * 0.22;
      line
        ..color = col
        ..strokeWidth = 3 * s;
      for (final (x, y, dx, dy) in [(bx, by, 1, 1), (bx + bw, by, -1, 1), (bx, by + bh, 1, -1), (bx + bw, by + bh, -1, -1)]) {
        canvas.drawPath(Path()
          ..moveTo(x, y + dy * c)
          ..lineTo(x, y)
          ..lineTo(x + dx * c, y), line);                                              // corner marks only
      }
      final e = expression;
      if (e != null) {
        final look = faceLook[e] ?? e;
        final text = 'สีหน้า · $look · ${faceClassName[e] ?? e}${e != 'unknown' && confidence > 0.15 ? ' ${(confidence * 100).round()}%' : ''}';
        _pill(canvas, text, bx + bw, by - 6 * s, active ? _faceOn : const Color(0xEB0D9488), 13 * s, w);
      }
    }
  }

  /// A rounded label whose right end sits at (x, y) above the face box — the web's pill(); kept readable when the picture is mirrored.
  void _pill(Canvas canvas, String text, double x, double y, Color bg, double px, double width) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: TextStyle(color: Colors.white, fontSize: px, fontWeight: FontWeight.w600)),
      textDirection: TextDirection.ltr,
    )..layout();
    final ph = px + 12, pw = tp.width + 22;
    final top = math.max(y, ph + 4) - ph - 4;
    canvas.save();
    if (mirrored) {                                                                  // the canvas is flipped with the picture: flip the label back
      canvas.translate(x, 0);
      canvas.scale(-1, 1);
    } else {
      canvas.translate(x - pw, 0);
    }
    final left = 0.0;
    canvas.drawRRect(RRect.fromLTRBR(left, top, left + pw, top + ph, Radius.circular(ph / 2)), Paint()..color = bg);
    tp.paint(canvas, Offset(left + 11, top + (ph - tp.height) / 2));
    canvas.restore();
  }

  @override
  bool shouldRepaint(_Painter o) => !identical(o.f, f) || o.active != active || o.expression != expression || o.confidence != confidence;
}
