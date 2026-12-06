import 'package:material_ui/material_ui.dart';

import '../core/models.dart';
import '../core/theme.dart';
import 'home_page.dart';
import 'result_view.dart';
import 'widgets.dart';

class HistoryPage extends StatelessWidget {
  const HistoryPage({super.key});

  @override
  Widget build(BuildContext context) {
    final st = AppScope.of(context);
    final h = st.history;
    return SafeArea(
      bottom: false,
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(20, 16, 12, 6),
          child: Row(children: [
            Expanded(child: Text('ประวัติการแปล', style: head(26))),
            if (h.isNotEmpty)
              TextButton.icon(
                onPressed: () async {
                  final ok = await showDialog<bool>(
                    context: context,
                    builder: (ctx) => AlertDialog(
                      title: const Text('ล้างประวัติทั้งหมด?'),
                      content: Text('ลบ ${h.length} รายการออกจากเครื่องนี้ (กู้คืนไม่ได้)'),
                      actions: [
                        TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('ยกเลิก')),
                        FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('ล้าง')),
                      ],
                    ),
                  );
                  if (ok == true) st.clearHistory();
                },
                icon: const Icon(Icons.delete_sweep_rounded, size: 20),
                label: const Text('ล้าง'),
              ),
          ]),
        ),
        Expanded(
          child: h.isEmpty
              ? const _Empty()
              : ListView.builder(
                  padding: const EdgeInsets.fromLTRB(20, 6, 20, 130),
                  itemCount: h.length,
                  itemBuilder: (_, i) => Entrance(
                    index: i.clamp(0, 8),
                    child: Dismissible(
                      key: ObjectKey(h[i]),
                      direction: DismissDirection.endToStart,
                      onDismissed: (_) => st.removeResult(h[i]),
                      background: Container(
                        margin: const EdgeInsets.only(bottom: 12),
                        alignment: Alignment.centerRight,
                        padding: const EdgeInsets.only(right: 24),
                        decoration: BoxDecoration(color: C.rec.withValues(alpha: .12), borderRadius: BorderRadius.circular(22)),
                        child: const Icon(Icons.delete_rounded, color: C.rec),
                      ),
                      child: HistoryTile(r: h[i]),
                    ),
                  ),
                ),
        ),
      ]),
    );
  }
}

class HistoryTile extends StatelessWidget {
  const HistoryTile({super.key, required this.r});
  final TranslateResult r;

  @override
  Widget build(BuildContext context) {
    final minP = AppScope.of(context).settings.minP;
    final shown = r.shown(minP);
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Pressable(
        scale: .98,
        onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => _HistoryDetail(r: r))),
        child: SoftCard(
          padding: const EdgeInsets.fromLTRB(16, 14, 12, 14),
          radius: 22,
          child: Row(children: [
            Container(
              width: 44,
              height: 44,
              decoration: BoxDecoration(color: shown.text.isEmpty ? C.teal100 : C.teal600, borderRadius: BorderRadius.circular(14)),
              child: Icon(r.source == 'gallery' ? Icons.video_library_rounded : Icons.sign_language_rounded,
                  color: shown.text.isEmpty ? C.teal300 : Colors.white, size: 22),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(resultHeadline(r, minP),
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700, color: shown.text.isEmpty ? C.ink3 : C.ink)),
                const SizedBox(height: 3),
                Text('${timeAgo(r.at)} · ${r.durationS.toStringAsFixed(1)} วิ · ${r.signs.length} คำ${shown.tentative && shown.text.isNotEmpty ? ' · ไม่แน่ใจ' : ''}',
                    style: const TextStyle(fontSize: 12.5, color: C.ink3)),
              ]),
            ),
            const Icon(Icons.chevron_right_rounded, color: C.ink4),
          ]),
        ),
      ),
    );
  }
}

class _HistoryDetail extends StatelessWidget {
  const _HistoryDetail({required this.r});
  final TranslateResult r;

  @override
  Widget build(BuildContext context) => Scaffold(appBar: AppBar(title: const Text('ผลการแปล')), body: ResultView(r: r));
}

class _Empty extends StatelessWidget {
  const _Empty();

  @override
  Widget build(BuildContext context) => Center(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(40, 0, 40, 120),
          child: Entrance(
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              Container(
                width: 96,
                height: 96,
                decoration: const BoxDecoration(color: C.teal100, shape: BoxShape.circle),
                child: const Icon(Icons.history_toggle_off_rounded, color: C.teal600, size: 44),
              ),
              const SizedBox(height: 18),
              Text('ยังไม่มีประวัติ', style: head(20)),
              const SizedBox(height: 6),
              const Text('ผลการแปลภาษามือจะถูกเก็บไว้ที่นี่ (เฉพาะในเครื่องนี้)', textAlign: TextAlign.center, style: TextStyle(color: C.ink3)),
            ]),
          ),
        ),
      );
}
