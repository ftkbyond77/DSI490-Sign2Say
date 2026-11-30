import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../core/api.dart';
import '../core/models.dart';
import '../core/theme.dart';
import 'avatar_page.dart';
import 'widgets.dart';

/// Text → Thai Sign Language: the reverse service orders the words into TSL signs (gloss list); the 3D avatar plays them.
class TextSignPage extends StatefulWidget {
  const TextSignPage({super.key});

  @override
  State<TextSignPage> createState() => _TextSignPageState();
}

class _TextSignPageState extends State<TextSignPage> {
  final _text = TextEditingController();
  final _focus = FocusNode();
  List<String> _examples = const ['สวัสดีครับ ผมชื่อสมชาย', 'คุณชื่ออะไร', 'ห้องน้ำอยู่ที่ไหน', 'ขอบคุณมากครับ', 'ฉันหิวข้าว'];
  T2SResult? _r;
  String? _error;
  bool _busy = false;
  String _asked = '';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      if (!mounted) return;
      final ex = await AppScope.read(context).api.examples();
      if (mounted && ex.isNotEmpty) setState(() => _examples = ex);
    });
  }

  @override
  void dispose() {
    _text.dispose();
    _focus.dispose();
    super.dispose();
  }

  Future<void> _go([String? t]) async {
    final text = (t ?? _text.text).trim();
    if (text.isEmpty || _busy) return;
    if (t != null) _text.text = t;
    _focus.unfocus();
    HapticFeedback.lightImpact();
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final r = await AppScope.read(context).api.textToSign(text);
      if (!mounted) return;
      setState(() {
        _r = r;
        _asked = text;
      });
    } on ApiError catch (e) {
      if (mounted) setState(() => _error = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = _r;
    return SafeArea(
      bottom: false,
      child: GestureDetector(
        onTap: () => _focus.unfocus(),
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 16, 20, 130),
          children: [
            Entrance(child: Text('ข้อความ → ท่ามือ', style: head(26))),
            const SizedBox(height: 4),
            const Entrance(index: 1, child: Text('พิมพ์ภาษาไทยหรืออังกฤษ ระบบจะเรียงเป็นท่ามือไทยให้', style: TextStyle(color: C.ink3))),
            const SizedBox(height: 18),
            Entrance(
              index: 2,
              child: Container(
                decoration: BoxDecoration(borderRadius: BorderRadius.circular(22), boxShadow: C.shadow(.6)),
                child: TextField(
                  controller: _text,
                  focusNode: _focus,
                  minLines: 2,
                  maxLines: 5,
                  maxLength: 300,
                  textInputAction: TextInputAction.done,
                  onSubmitted: (_) => _go(),
                  style: const TextStyle(fontSize: 18),
                  decoration: InputDecoration(
                    hintText: 'เช่น ฉันหิวข้าว',
                    counterText: '',
                    suffixIcon: ValueListenableBuilder(
                      valueListenable: _text,
                      builder: (_, v, _) => v.text.isEmpty
                          ? const SizedBox.shrink()
                          : IconButton(icon: const Icon(Icons.close_rounded, color: C.ink4), onPressed: () => _text.clear()),
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 12),
            Entrance(
              index: 3,
              child: SizedBox(
                height: 40,
                child: ListView.separated(
                  scrollDirection: Axis.horizontal,
                  itemCount: _examples.length,
                  separatorBuilder: (_, _) => const SizedBox(width: 8),
                  itemBuilder: (_, i) => Pressable(
                    onTap: () => _go(_examples[i]),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 14),
                      alignment: Alignment.center,
                      decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(999), border: Border.all(color: C.teal200)),
                      child: Text(_examples[i], style: const TextStyle(color: C.teal800, fontWeight: FontWeight.w600)),
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 16),
            Entrance(
              index: 4,
              child: ValueListenableBuilder(
                valueListenable: _text,
                builder: (_, v, _) => FilledButton.icon(
                  onPressed: v.text.trim().isEmpty || _busy ? null : _go,
                  icon: _busy
                      ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2.4, color: Colors.white))
                      : const Icon(Icons.sign_language_rounded),
                  label: Text(_busy ? 'กำลังแปล…' : 'แปลเป็นท่ามือ'),
                ),
              ),
            ),
            const SizedBox(height: 22),
            AnimatedSwitcher(
              duration: M.slow,
              switchInCurve: M.out,
              child: _error != null
                  ? _ErrorCard(key: ValueKey(_error), text: _error!)
                  : r == null
                      ? const SizedBox.shrink()
                      : _T2SResultView(key: ValueKey(r), r: r, text: _asked),
            ),
          ],
        ),
      ),
    );
  }
}

class _T2SResultView extends StatelessWidget {
  const _T2SResultView({super.key, required this.r, required this.text});
  final T2SResult r;
  final String text;

  @override
  Widget build(BuildContext context) {
    final api = AppScope.of(context).api;
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Entrance(
        child: Container(
          padding: const EdgeInsets.all(20),
          decoration: BoxDecoration(gradient: C.deepGradient, borderRadius: BorderRadius.circular(26), boxShadow: C.shadow(1.1)),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              const Text('ลำดับท่ามือไทย', style: TextStyle(color: Colors.white70, fontWeight: FontWeight.w600)),
              const Spacer(),
              if (r.coverage != null)
                Text('มีท่าบันทึก ${(r.coverage! * 100).round()}%', style: const TextStyle(color: Colors.white70, fontSize: 12.5)),
            ]),
            const SizedBox(height: 14),
            Wrap(spacing: 8, runSpacing: 10, children: [
              for (final (i, u) in r.units.indexed) _UnitChip(u: u, i: i),
            ]),
            if (r.thai.isNotEmpty && r.thai != text) ...[
              const SizedBox(height: 14),
              Text('แปลเป็นไทย: ${r.thai}', style: const TextStyle(color: Colors.white70, fontSize: 13.5)),
            ],
          ]),
        ),
      ),
      const SizedBox(height: 14),
      Entrance(
        index: 2,
        child: OutlinedButton.icon(
          onPressed: () => openAvatar(context, api.avatarPage(text), text),
          icon: const Icon(Icons.view_in_ar_rounded),
          label: const Text('ดูอวาตาร์ 3D ทำท่า'),
        ),
      ),
      const SizedBox(height: 14),
      const Entrance(
        index: 3,
        child: Row(children: [
          _Legend(color: C.teal600, label: 'ท่าที่บันทึกไว้'),
          SizedBox(width: 14),
          _Legend(color: C.amber700, label: 'สะกดนิ้ว'),
          SizedBox(width: 14),
          _Legend(color: C.ink4, label: 'ไม่มีท่า (ข้อความ)'),
        ]),
      ),
    ]);
  }
}

Color _unitColor(String kind) => switch (kind) {
      'sign' || 'phrase' => C.teal600,
      'fingerspell' => C.amber700,
      _ => C.ink4,
    };

class _UnitChip extends StatelessWidget {
  const _UnitChip({required this.u, required this.i});
  final SignUnit u;
  final int i;

  @override
  Widget build(BuildContext context) => TweenAnimationBuilder<double>(
        tween: Tween(begin: 0, end: 1),
        duration: Duration(milliseconds: 380 + 80 * i.clamp(0, 10)),
        curve: M.spring,
        builder: (_, t, c) => Transform.scale(scale: .6 + .4 * t, child: Opacity(opacity: t.clamp(0, 1), child: c)),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(14)),
          child: Row(mainAxisSize: MainAxisSize.min, children: [
            Container(width: 8, height: 8, decoration: BoxDecoration(color: _unitColor(u.kind), shape: BoxShape.circle)),
            const SizedBox(width: 8),
            Text(u.gloss, style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 16, color: C.ink)),
          ]),
        ),
      );
}

class _Legend extends StatelessWidget {
  const _Legend({required this.color, required this.label});
  final Color color;
  final String label;

  @override
  Widget build(BuildContext context) => Row(mainAxisSize: MainAxisSize.min, children: [
        Container(width: 8, height: 8, decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
        const SizedBox(width: 6),
        Text(label, style: const TextStyle(fontSize: 12, color: C.ink3)),
      ]);
}

class _ErrorCard extends StatelessWidget {
  const _ErrorCard({super.key, required this.text});
  final String text;

  @override
  Widget build(BuildContext context) => SoftCard(
        child: Row(children: [
          const Icon(Icons.cloud_off_rounded, color: C.rec),
          const SizedBox(width: 12),
          Expanded(child: Text(text, style: const TextStyle(color: C.ink2))),
        ]),
      );
}
