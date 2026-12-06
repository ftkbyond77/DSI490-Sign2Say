import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../core/edge.dart';
import '../core/models.dart';
import '../core/theme.dart';
import 'history_page.dart';
import 'settings_page.dart';
import 'shell.dart';
import 'widgets.dart';

class HomePage extends StatelessWidget {
  const HomePage({super.key, required this.onTab});
  final ValueChanged<int> onTab;

  @override
  Widget build(BuildContext context) {
    final st = AppScope.of(context);
    final recent = st.history.take(3).toList();
    return SafeArea(
      bottom: false,
      child: RefreshIndicator(
        color: C.teal600,
        onRefresh: st.refreshStatus,
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 130),
          children: [
            Entrance(
              child: Row(children: [
                const LogoMark(size: 42),
                const SizedBox(width: 12),
                Text('ThaiSLM', style: head(22)),
                const Spacer(),
                ServerPill(onTap: () => openSettings(context)),
              ]),
            ),
            const SizedBox(height: 26),
            Entrance(index: 1, child: Text(greeting(), style: const TextStyle(fontSize: 15, color: C.ink3, fontWeight: FontWeight.w600))),
            const SizedBox(height: 4),
            Entrance(index: 1, child: Text('วันนี้อยากสื่อสาร\nแบบไหนดี?', style: head(30, h: 1.25))),
            const SizedBox(height: 22),
            Entrance(index: 2, child: _HeroCard(onTap: () => Shell.openCamera(context))),
            const SizedBox(height: 14),
            Entrance(
              index: 3,
              child: Row(children: [
                Expanded(
                  child: _MiniCard(
                    icon: Icons.translate_rounded,
                    title: 'ข้อความ → ท่ามือ',
                    body: 'พิมพ์แล้วดูอวาตาร์ทำท่า',
                    onTap: () => onTab(1),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: _MiniCard(
                    icon: Icons.history_rounded,
                    title: 'ประวัติการแปล',
                    body: st.history.isEmpty ? 'ยังไม่มีรายการ' : '${st.history.length} ประโยค',
                    onTap: () => onTab(2),
                  ),
                ),
              ]),
            ),
            const SizedBox(height: 26),
            if (recent.isNotEmpty) ...[
              Entrance(
                index: 4,
                child: Caption('ล่าสุด', trailing: TextButton(onPressed: () => onTab(2), child: const Text('ดูทั้งหมด'))),
              ),
              for (final (i, r) in recent.indexed) Entrance(index: 5 + i, child: HistoryTile(r: r)),
            ] else
              const Entrance(index: 4, child: _Tips()),
          ],
        ),
      ),
    );
  }
}

/// The main action: a deep teal card with a gently waving hand.
class _HeroCard extends StatefulWidget {
  const _HeroCard({required this.onTap});
  final VoidCallback onTap;

  @override
  State<_HeroCard> createState() => _HeroCardState();
}

class _HeroCardState extends State<_HeroCard> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 3200))..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Pressable(
        onTap: widget.onTap,
        scale: .98,
        child: Container(
          height: 210,
          decoration: BoxDecoration(gradient: C.heroGradient, borderRadius: BorderRadius.circular(30), boxShadow: C.shadow(1.3)),
          clipBehavior: Clip.antiAlias,
          child: Stack(children: [
            AnimatedBuilder(
              animation: _c,
              builder: (_, _) {
                final t = _c.value * 2 * math.pi;
                return Stack(children: [
                  Positioned(right: -40 + 6 * math.sin(t), top: -50, child: _blob(180, .10)),
                  Positioned(right: 40, bottom: -70 + 8 * math.cos(t), child: _blob(150, .08)),
                  Positioned(
                    right: 22,
                    top: 34,
                    child: Transform.rotate(
                      angle: -0.25 + 0.22 * math.sin(t * 2) * (math.sin(t) > 0 ? 1 : 0.25),
                      alignment: Alignment.bottomCenter,
                      child: const Icon(Icons.waving_hand_rounded, color: Colors.white, size: 74),
                    ),
                  ),
                ]);
              },
            ),
            Padding(
              padding: const EdgeInsets.all(22),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                  decoration: BoxDecoration(color: Colors.white.withValues(alpha: .16), borderRadius: BorderRadius.circular(999)),
                  child: const Text('ภาษามือ → ข้อความ + เสียง', style: TextStyle(color: Colors.white, fontSize: 12.5, fontWeight: FontWeight.w600)),
                ),
                const Spacer(),
                Text('แปลภาษามือ', style: head(28, c: Colors.white)),
                const SizedBox(height: 4),
                Text(Edge.supported ? 'ยกมือทำท่าได้เลย — แปลสด หรือกดเริ่ม–หยุด' : 'ถ่ายหนึ่งประโยค แล้วรอผลจากคลาวด์',
                    style: const TextStyle(color: Colors.white70, fontSize: 14.5)),
                const SizedBox(height: 14),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                  decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(16)),
                  child: const Row(mainAxisSize: MainAxisSize.min, children: [
                    Icon(Icons.videocam_rounded, color: C.teal800, size: 20),
                    SizedBox(width: 8),
                    Text('เปิดกล้อง', style: TextStyle(color: C.teal800, fontWeight: FontWeight.w700)),
                    SizedBox(width: 4),
                    Icon(Icons.arrow_forward_rounded, color: C.teal800, size: 18),
                  ]),
                ),
              ]),
            ),
          ]),
        ),
      );

  Widget _blob(double s, double a) =>
      Container(width: s, height: s, decoration: BoxDecoration(shape: BoxShape.circle, color: Colors.white.withValues(alpha: a)));
}

class _MiniCard extends StatelessWidget {
  const _MiniCard({required this.icon, required this.title, required this.body, required this.onTap});
  final IconData icon;
  final String title, body;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Pressable(
        onTap: onTap,
        child: SoftCard(
          padding: const EdgeInsets.all(16),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Container(
              width: 40,
              height: 40,
              decoration: BoxDecoration(color: C.teal100, borderRadius: BorderRadius.circular(13)),
              child: Icon(icon, color: C.teal700, size: 21),
            ),
            const SizedBox(height: 12),
            Text(title, style: head(15.5, w: FontWeight.w600)),
            const SizedBox(height: 2),
            Text(body, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(fontSize: 12.5, color: C.ink3)),
          ]),
        ),
      );
}

class _Tips extends StatelessWidget {
  const _Tips();

  @override
  Widget build(BuildContext context) {
    const tips = [
      (Icons.accessibility_new_rounded, 'ให้กล้องเห็นตั้งแต่ศีรษะถึงเอว'),
      (Icons.wb_sunny_rounded, 'อยู่ในที่สว่าง ฉากหลังไม่รก'),
      (Icons.back_hand_rounded, 'ทำท่าที่ระดับอก ไม่ยื่นมือเข้าหากล้อง'),
      (Icons.short_text_rounded, 'หนึ่งคลิปต่อหนึ่งประโยค เช่น “ฉัน รัก เพื่อน”'),
    ];
    return SoftCard(
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text('เคล็ดลับให้แปลแม่นขึ้น', style: head(16, w: FontWeight.w600)),
        const SizedBox(height: 12),
        for (final (i, t) in tips)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: Row(children: [
              Icon(i, size: 20, color: C.teal600),
              const SizedBox(width: 12),
              Expanded(child: Text(t, style: const TextStyle(color: C.ink2))),
            ]),
          ),
      ]),
    );
  }
}

/// Used by the home (recent) and the history list.
String resultHeadline(TranslateResult r, double minP) {
  final t = r.shown(minP).text;
  return t.isEmpty ? (r.signs.isEmpty ? 'ไม่พบท่ามือ' : 'ยังไม่มั่นใจพอจะแปล') : t;
}
