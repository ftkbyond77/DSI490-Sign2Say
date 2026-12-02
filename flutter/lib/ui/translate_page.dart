import 'dart:async';
import 'dart:math' as math;

import 'package:camera/camera.dart' show XFile;
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../core/api.dart';
import '../core/models.dart';
import '../core/theme.dart';
import 'result_view.dart';
import 'widgets.dart';

/// One translation with live progress → the result (saved to the history, spoken if the user wants). Either a clip the SERVER reads
/// ([file]: the cloud path — web build, iOS, or the "server extraction" setting) or a [job] that already yields progress + the result
/// (Android: the phone extracts the landmarks itself, SignEngine.translateFile).
class TranslatePage extends StatefulWidget {
  const TranslatePage({super.key, this.file, this.job, this.source = 'camera'}) : assert(file != null || job != null);
  final XFile? file;
  final Stream<Object> Function()? job;
  final String source;

  @override
  State<TranslatePage> createState() => _TranslatePageState();
}

const _cloudSteps = [
  ('upload', 'ส่งวิดีโอขึ้นเซิร์ฟเวอร์', Icons.cloud_upload_rounded),
  ('mediapipe', 'ตรวจจับมือ ใบหน้า และท่าทาง', Icons.accessibility_new_rounded),
  ('signs', 'อ่านท่ามือทีละคำ', Icons.back_hand_rounded),
  ('face', 'อ่านสีหน้าและไวยากรณ์ใบหน้า', Icons.face_rounded),
  ('language', 'เรียบเรียงเป็นประโยค', Icons.auto_awesome_rounded),
];

const _edgeSteps = [
  ('extract', 'ตรวจจับมือ ใบหน้า และท่าทางบนเครื่อง', Icons.phone_android_rounded),
  ('upload', 'ส่งจุด landmark ขึ้นคลาวด์ (ไม่ส่งวิดีโอ)', Icons.cloud_upload_rounded),
  ('signs', 'อ่านท่ามือทีละคำ', Icons.back_hand_rounded),
  ('face', 'อ่านสีหน้าและไวยากรณ์ใบหน้า', Icons.face_rounded),
  ('language', 'เรียบเรียงเป็นประโยค', Icons.auto_awesome_rounded),
];

int _stepOf(String stage, bool edge) => switch (stage) {
      'extract' => 0,
      'upload' || 'received' => edge ? 1 : 0,
      'mediapipe' => 1,
      'schema' || 'tagger' || 'spotting' => 2,
      'face' => 3,
      'language' || 'tts' => 4,
      _ => -1,
    };

class _TranslatePageState extends State<TranslatePage> {
  StreamSubscription<Object>? _sub;
  int _step = 0;
  double _p = 0;
  TranslateResult? _result;
  ApiError? _error;
  final _t0 = DateTime.now();

  @override
  void initState() {
    super.initState();
    _start();
  }

  void _start() {
    final st = AppScope.read(context);
    setState(() {
      _step = 0;
      _p = 0;
      _error = null;
      _result = null;
    });
    _sub?.cancel();
    final job = widget.job;
    _sub = (job != null ? job() : st.api.translateVideo(widget.file!, st.settings, source: widget.source)).listen(
      (e) {
        if (!mounted) return;
        if (e is Progress) {
          final s = _stepOf(e.stage, job != null);
          setState(() {
            if (s > _step) _step = s;
            _p = math.max(_p, e.p);
          });
        } else if (e is TranslateResult) {
          _done(e);
        }
      },
      onError: (Object e) {
        if (!mounted) return;
        HapticFeedback.heavyImpact();
        setState(() => _error = e is ApiError ? e : ApiError('$e'));
      },
      cancelOnError: true,
    );
  }

  void _done(TranslateResult r) {
    final st = AppScope.read(context);
    HapticFeedback.mediumImpact();
    setState(() {
      _result = r;
      _p = 1;
    });
    st.addResult(r);
    if (st.settings.autoSpeak && TranslateResult.sayable(r.spokenText(st.settings.minP))) {
      speakResult(context, r);
    }
  }

  @override
  void dispose() {
    _sub?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final r = _result;
    return Scaffold(
      appBar: AppBar(
        leading: IconButton(icon: const Icon(Icons.close_rounded), onPressed: () => Navigator.of(context).pop()),
        title: Text(r != null ? 'ผลการแปล' : _error != null ? 'แปลไม่สำเร็จ' : 'กำลังแปล…'),
      ),
      body: AnimatedSwitcher(
        duration: M.slow,
        switchInCurve: M.out,
        transitionBuilder: (c, a) => FadeTransition(opacity: a, child: SlideTransition(position: Tween(begin: const Offset(0, .04), end: Offset.zero).animate(a), child: c)),
        child: r != null
            ? ResultView(
                key: const ValueKey('result'),
                r: r,
                actions: Row(children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: () => Navigator.of(context).pop('again'),
                      icon: const Icon(Icons.videocam_rounded),
                      label: const Text('แปลประโยคต่อไป'),
                    ),
                  ),
                ]),
              )
            : _error != null
                ? _ErrorView(key: const ValueKey('error'), error: _error!, onRetry: _start)
                : _Processing(key: const ValueKey('processing'), step: _step, p: _p, since: _t0, edge: widget.job != null),
      ),
    );
  }
}

class _Processing extends StatelessWidget {
  const _Processing({super.key, required this.step, required this.p, required this.since, this.edge = false});
  final int step;
  final double p;
  final DateTime since;
  final bool edge;

  @override
  Widget build(BuildContext context) {
    return ListView(padding: const EdgeInsets.fromLTRB(24, 12, 24, 32), children: [
      const Center(child: _Orb()),
      const SizedBox(height: 24),
      Center(child: Text('กำลังแปลภาษามือ', style: head(22))),
      const SizedBox(height: 6),
      Center(
          child: Text(edge ? 'แยกจุดบนเครื่อง แล้วให้คลาวด์อ่านคำ — ไม่ส่งวิดีโอ' : 'ประมวลผลบนคลาวด์ — โทรศัพท์ไม่ต้องทำงานหนัก',
              style: const TextStyle(color: C.ink3))),
      const SizedBox(height: 22),
      ClipRRect(
        borderRadius: BorderRadius.circular(99),
        child: TweenAnimationBuilder<double>(
          tween: Tween(begin: 0, end: p <= 0.02 ? 0.04 : p),
          duration: M.slow,
          curve: M.out,
          builder: (_, v, _) => LinearProgressIndicator(value: v, minHeight: 8, backgroundColor: C.teal100, color: C.teal600),
        ),
      ),
      const SizedBox(height: 22),
      for (var i = 0; i < 5; i++) _StepRow(step: (edge ? _edgeSteps : _cloudSteps)[i], i: i, state: i < step ? 2 : i == step ? 1 : 0),
    ]);
  }
}

class _StepRow extends StatelessWidget {
  const _StepRow({required this.step, required this.i, required this.state});
  final (String, String, IconData) step;
  final int i;
  final int state; // 0 waiting · 1 running · 2 done

  @override
  Widget build(BuildContext context) {
    final (_, label, icon) = step;
    return Entrance(
      index: i,
      child: AnimatedContainer(
        duration: M.med,
        curve: M.out,
        margin: const EdgeInsets.only(bottom: 10),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        decoration: BoxDecoration(
          color: state == 1 ? Colors.white : Colors.white.withValues(alpha: state == 2 ? .7 : .45),
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: state == 1 ? C.teal300 : Colors.transparent, width: 1.5),
          boxShadow: state == 1 ? C.shadow(.5) : null,
        ),
        child: Row(children: [
          AnimatedContainer(
            duration: M.med,
            width: 38,
            height: 38,
            decoration: BoxDecoration(color: state == 0 ? C.teal100 : C.teal600, borderRadius: BorderRadius.circular(12)),
            child: AnimatedSwitcher(
              duration: M.med,
              child: state == 2
                  ? const Icon(Icons.check_rounded, color: Colors.white, key: ValueKey('ok'))
                  : Icon(icon, color: state == 0 ? C.teal300 : Colors.white, size: 20, key: const ValueKey('ic')),
            ),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Text(label,
                style: TextStyle(fontWeight: state == 1 ? FontWeight.w700 : FontWeight.w500, color: state == 0 ? C.ink4 : C.ink, fontSize: 15)),
          ),
          if (state == 1) const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2.4, color: C.teal600)),
        ]),
      ),
    );
  }
}

/// A breathing teal orb with a hand — the "working" visual.
class _Orb extends StatefulWidget {
  const _Orb();
  @override
  State<_Orb> createState() => _OrbState();
}

class _OrbState extends State<_Orb> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 2400))..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
        animation: _c,
        builder: (_, _) {
          final t = _c.value * 2 * math.pi;
          return SizedBox(
            width: 150,
            height: 150,
            child: Stack(alignment: Alignment.center, children: [
              for (var k = 0; k < 3; k++)
                Transform.scale(
                  scale: 0.75 + 0.25 * ((_c.value + k / 3) % 1),
                  child: Container(
                    decoration: BoxDecoration(shape: BoxShape.circle, color: C.teal300.withValues(alpha: 0.22 * (1 - ((_c.value + k / 3) % 1)))),
                  ),
                ),
              Container(
                width: 92,
                height: 92,
                decoration: BoxDecoration(shape: BoxShape.circle, gradient: C.heroGradient, boxShadow: C.shadow(1.2)),
                child: Transform.rotate(angle: 0.25 * math.sin(t), child: const Icon(Icons.sign_language_rounded, color: Colors.white, size: 44)),
              ),
            ]),
          );
        },
      );
}

class _ErrorView extends StatelessWidget {
  const _ErrorView({super.key, required this.error, required this.onRetry});
  final ApiError error;
  final VoidCallback onRetry;

  @override
  Widget build(BuildContext context) => Center(
        child: Padding(
          padding: const EdgeInsets.all(28),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Container(
              width: 84,
              height: 84,
              decoration: BoxDecoration(color: C.rec.withValues(alpha: .1), shape: BoxShape.circle),
              child: const Icon(Icons.cloud_off_rounded, color: C.rec, size: 40),
            ),
            const SizedBox(height: 18),
            Text(error.message, textAlign: TextAlign.center, style: head(18, w: FontWeight.w600)),
            const SizedBox(height: 24),
            Row(children: [
              Expanded(child: OutlinedButton(onPressed: () => Navigator.of(context).pop('again'), child: const Text('ถ่ายใหม่'))),
              if (error.retry) ...[
                const SizedBox(width: 12),
                Expanded(child: FilledButton(onPressed: onRetry, child: const Text('ลองส่งอีกครั้ง'))),
              ],
            ]),
          ]),
        ),
      );
}
