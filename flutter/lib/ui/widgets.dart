import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../core/settings.dart';
import '../core/theme.dart';

/// Gives every screen the one AppState and rebuilds dependants when it changes.
class AppScope extends InheritedNotifier<AppState> {
  const AppScope({super.key, required AppState state, required super.child}) : super(notifier: state);

  static AppState of(BuildContext context) => context.dependOnInheritedWidgetOfExactType<AppScope>()!.notifier!;
  static AppState read(BuildContext context) => context.getInheritedWidgetOfExactType<AppScope>()!.notifier!;
}

/// Rise-and-fade entrance, staggered by [index].
class Entrance extends StatelessWidget {
  const Entrance({super.key, required this.child, this.index = 0, this.dy = 18});
  final Widget child;
  final int index;
  final double dy;

  @override
  Widget build(BuildContext context) {
    final reduce = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    if (reduce) return child;
    return TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: 1),
      duration: M.slow + Duration(milliseconds: 60 * index),
      curve: Interval((60 * index) / (560 + 60 * index), 1, curve: M.out),
      builder: (_, t, c) => Opacity(opacity: t, child: Transform.translate(offset: Offset(0, dy * (1 - t)), child: c)),
      child: child,
    );
  }
}

/// Scales down a little while pressed (tactile feedback) + a light haptic.
class Pressable extends StatefulWidget {
  const Pressable({super.key, required this.child, this.onTap, this.scale = 0.96, this.haptic = true});
  final Widget child;
  final VoidCallback? onTap;
  final double scale;
  final bool haptic;

  @override
  State<Pressable> createState() => _PressableState();
}

class _PressableState extends State<Pressable> {
  bool _down = false;

  void _set(bool v) {
    if (_down != v && mounted) setState(() => _down = v);
  }

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onTap != null;
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapDown: enabled ? (_) => _set(true) : null,
      onTapUp: enabled ? (_) => _set(false) : null,
      onTapCancel: enabled ? () => _set(false) : null,
      onTap: enabled
          ? () {
              if (widget.haptic) HapticFeedback.selectionClick();
              widget.onTap!();
            }
          : null,
      child: AnimatedScale(scale: _down ? widget.scale : 1, duration: M.fast, curve: M.out, child: widget.child),
    );
  }
}

/// A dot that pulses while [live].
class PulseDot extends StatefulWidget {
  const PulseDot({super.key, required this.color, this.live = true, this.size = 9});
  final Color color;
  final bool live;
  final double size;

  @override
  State<PulseDot> createState() => _PulseDotState();
}

class _PulseDotState extends State<PulseDot> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 1400));

  @override
  void initState() {
    super.initState();
    if (widget.live) _c.repeat();
  }

  @override
  void didUpdateWidget(PulseDot old) {
    super.didUpdateWidget(old);
    if (widget.live && !_c.isAnimating) _c.repeat();
    if (!widget.live && _c.isAnimating) _c.stop();
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.size;
    return SizedBox(
      width: s * 2.4,
      height: s * 2.4,
      child: AnimatedBuilder(
        animation: _c,
        builder: (_, _) => Stack(alignment: Alignment.center, children: [
          if (widget.live)
            Container(
              width: s + s * 1.4 * _c.value,
              height: s + s * 1.4 * _c.value,
              decoration: BoxDecoration(shape: BoxShape.circle, color: widget.color.withValues(alpha: 0.35 * (1 - _c.value))),
            ),
          Container(width: s, height: s, decoration: BoxDecoration(shape: BoxShape.circle, color: widget.color)),
        ]),
      ),
    );
  }
}

/// White rounded card with the app's soft teal shadow.
class SoftCard extends StatelessWidget {
  const SoftCard({super.key, required this.child, this.padding = const EdgeInsets.all(18), this.color = Colors.white, this.radius = 24});
  final Widget child;
  final EdgeInsetsGeometry padding;
  final Color color;
  final double radius;

  @override
  Widget build(BuildContext context) => Container(
        padding: padding,
        decoration: BoxDecoration(color: color, borderRadius: BorderRadius.circular(radius), boxShadow: C.shadow(0.7)),
        child: child,
      );
}

/// The product mark (logo/resolution_logo1.png → assets/logo.png) on a tilted light tile.
class LogoMark extends StatelessWidget {
  const LogoMark({super.key, this.size = 44, this.light = false});
  final double size;
  final bool light;

  @override
  Widget build(BuildContext context) => Transform.rotate(
        angle: -0.1,
        child: Container(
          width: size,
          height: size,
          decoration: BoxDecoration(
            color: Colors.white,
            borderRadius: BorderRadius.circular(size * 0.32),
            boxShadow: light ? null : [BoxShadow(color: C.teal800.withValues(alpha: .35), blurRadius: 16, offset: const Offset(0, 6))],
          ),
          padding: EdgeInsets.all(size * 0.12),
          child: Image.asset('assets/logo.png', filterQuality: FilterQuality.medium),
        ),
      );
}

/// Server status: a pill with a pulsing dot (green = sign service up, amber = starting, red = unreachable).
class ServerPill extends StatelessWidget {
  const ServerPill({super.key, this.onTap, this.dark = false});
  final VoidCallback? onTap;
  final bool dark;

  @override
  Widget build(BuildContext context) {
    final st = AppScope.of(context);
    final s = st.status;
    final (Color c, String t) = s == null
        ? (C.ink4, st.checking ? 'กำลังตรวจสอบเซิร์ฟเวอร์…' : 'ยังไม่ได้ตรวจสอบ')
        : s.sign.ok
            ? (C.ok, 'เซิร์ฟเวอร์พร้อม')
            : s.anyUp || s.sign.detail == 'กำลังเริ่ม'
                ? (C.amber700, 'เซิร์ฟเวอร์กำลังเริ่ม')
                : (C.rec, 'ติดต่อเซิร์ฟเวอร์ไม่ได้');
    return Pressable(
      onTap: onTap,
      child: AnimatedContainer(
        duration: M.med,
        padding: const EdgeInsets.fromLTRB(6, 4, 14, 4),
        decoration: BoxDecoration(
          color: dark ? Colors.white.withValues(alpha: .12) : Colors.white,
          borderRadius: BorderRadius.circular(999),
          border: Border.all(color: dark ? Colors.white24 : C.teal100),
        ),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          PulseDot(color: c, live: s == null || s.sign.ok, size: 8),
          AnimatedSwitcher(
            duration: M.med,
            child: Text(t, key: ValueKey(t), style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: dark ? Colors.white : C.ink2)),
          ),
        ]),
      ),
    );
  }
}

/// Section caption: small uppercase-like label.
class Caption extends StatelessWidget {
  const Caption(this.text, {super.key, this.color = C.ink3, this.trailing});
  final String text;
  final Color color;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(bottom: 10, top: 6),
        child: Row(children: [
          Expanded(child: Text(text, style: TextStyle(fontSize: 13.5, fontWeight: FontWeight.w700, color: color, letterSpacing: .2))),
          ?trailing,
        ]),
      );
}

String greeting([DateTime? now]) {
  final h = (now ?? DateTime.now()).hour;
  if (h < 11) return 'สวัสดีตอนเช้า';
  if (h < 16) return 'สวัสดีตอนบ่าย';
  if (h < 19) return 'สวัสดีตอนเย็น';
  return 'สวัสดีตอนค่ำ';
}

String timeAgo(DateTime t) {
  final d = DateTime.now().difference(t);
  if (d.inMinutes < 1) return 'เมื่อสักครู่';
  if (d.inHours < 1) return '${d.inMinutes} นาทีที่แล้ว';
  if (d.inDays < 1) return '${d.inHours} ชั่วโมงที่แล้ว';
  if (d.inDays < 7) return '${d.inDays} วันที่แล้ว';
  return '${t.day}/${t.month}/${t.year + 543}';
}
