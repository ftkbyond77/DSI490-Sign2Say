import 'dart:convert';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../core/audio.dart';
import '../core/models.dart';
import '../core/theme.dart';
import 'widgets.dart';

const statusLabel = {'accepted': 'มั่นใจ', 'uncertain': 'ไม่แน่ใจ', 'unknown': 'ไม่รู้จัก', 'transition': 'ช่วงเปลี่ยนท่า'};

Color statusColor(String s) => switch (s) {
      'accepted' => C.teal600,
      'uncertain' => C.amber700,
      'unknown' => C.ink4,
      _ => C.teal200,
    };

/// Speak a result: the audio the server attached, else the tts service on the text the screen shows.
Future<void> speakResult(BuildContext context, TranslateResult r) async {
  final st = AppScope.read(context);
  final messenger = ScaffoldMessenger.maybeOf(context);
  try {
    if (r.audioWavB64 != null && r.audioWavB64!.isNotEmpty) {
      await Voice.instance.play(base64Decode(r.audioWavB64!));
      return;
    }
    final text = r.spokenText(st.settings.minP);
    if (!TranslateResult.sayable(text)) {
      messenger?.showSnackBar(const SnackBar(content: Text('ไม่มีคำที่มั่นใจพอให้ออกเสียง')));
      return;
    }
    final wav = await st.api.speak(text, voice: st.settings.voice, emotion: r.speakEmotion, intensity: r.speakIntensity);
    await Voice.instance.play(wav);
  } catch (e) {
    messenger?.showSnackBar(SnackBar(content: Text('$e')));
  }
}

/// One result: the sentence (big), the words as chips, the timeline, face cues and details.
class ResultView extends StatelessWidget {
  const ResultView({super.key, required this.r, this.actions});
  final TranslateResult r;
  final Widget? actions;

  @override
  Widget build(BuildContext context) {
    final st = AppScope.of(context);
    final minP = st.settings.minP;
    final shown = r.shown(minP);
    final signs = r.signs;
    final cues = r.cues();
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 32),
      children: [
        Entrance(child: _SentenceCard(r: r, shown: shown, hasSigns: signs.isNotEmpty)),
        const SizedBox(height: 20),
        if (signs.isNotEmpty) ...[
          Entrance(index: 1, child: Caption('คำที่อ่านได้ (${signs.length})', trailing: Text('แตะคำเพื่อดูรายละเอียด', style: const TextStyle(fontSize: 12, color: C.ink4)))),
          Entrance(
            index: 2,
            child: Wrap(spacing: 8, runSpacing: 10, children: [
              for (var i = 0; i < signs.length; i++) _WordChip(s: signs[i], minP: minP, index: i),
            ]),
          ),
          const SizedBox(height: 18),
          Entrance(index: 3, child: _Timeline(r: r)),
        ],
        if (cues.isNotEmpty) ...[
          const SizedBox(height: 18),
          Entrance(
            index: 4,
            child: Wrap(spacing: 8, runSpacing: 8, children: [
              for (final c in cues)
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                  decoration: BoxDecoration(color: C.teal100, borderRadius: BorderRadius.circular(999)),
                  child: Row(mainAxisSize: MainAxisSize.min, children: [
                    const Icon(Icons.face_retouching_natural_rounded, size: 16, color: C.teal700),
                    const SizedBox(width: 6),
                    Text(c, style: const TextStyle(fontSize: 13, color: C.teal800, fontWeight: FontWeight.w600)),
                  ]),
                ),
            ]),
          ),
        ],
        if (actions != null) ...[const SizedBox(height: 24), Entrance(index: 5, child: actions!)],
        const SizedBox(height: 22),
        Entrance(index: 6, child: _Details(r: r)),
      ],
    );
  }
}

class _SentenceCard extends StatelessWidget {
  const _SentenceCard({required this.r, required this.shown, required this.hasSigns});
  final TranslateResult r;
  final ShownText shown;
  final bool hasSigns;

  @override
  Widget build(BuildContext context) {
    final text = shown.text;
    final empty = text.isEmpty;
    return Container(
      padding: const EdgeInsets.fromLTRB(22, 20, 14, 22),
      decoration: BoxDecoration(gradient: C.heroGradient, borderRadius: BorderRadius.circular(28), boxShadow: C.shadow(1.2)),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
            decoration: BoxDecoration(color: Colors.white.withValues(alpha: .16), borderRadius: BorderRadius.circular(999)),
            child: Text(empty ? 'ผลการแปล' : shown.tentative ? 'คำอ่านที่ยังไม่แน่ใจ' : 'ประโยคที่แปลได้',
                style: const TextStyle(color: Colors.white, fontSize: 12.5, fontWeight: FontWeight.w600)),
          ),
          const Spacer(),
          if (!empty) _SpeakButton(r: r),
          if (!empty)
            IconButton(
              tooltip: 'คัดลอก',
              onPressed: () {
                Clipboard.setData(ClipboardData(text: text));
                ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('คัดลอกข้อความแล้ว')));
              },
              icon: const Icon(Icons.copy_rounded, color: Colors.white70, size: 20),
            ),
        ]),
        const SizedBox(height: 12),
        AnimatedSwitcher(
          duration: M.med,
          child: Text(
            empty ? (hasSigns ? 'ยังไม่มั่นใจพอจะแปล — ลองทำท่าช้าลงและให้มืออยู่ในกรอบ' : 'ไม่พบท่ามือในคลิปนี้') : text,
            key: ValueKey(text),
            style: head(empty ? 18 : 28, c: empty ? Colors.white70 : Colors.white, w: empty ? FontWeight.w500 : FontWeight.w700, h: 1.35),
          ),
        ),
        if (!empty && r.language['meaning_th'] is String && (r.language['meaning_th'] as String).isNotEmpty && r.language['meaning_th'] != text) ...[
          const SizedBox(height: 8),
          Text('ความหมาย: ${r.language['meaning_th']}', style: const TextStyle(color: Colors.white70, fontSize: 14)),
        ],
      ]),
    );
  }
}

class _SpeakButton extends StatelessWidget {
  const _SpeakButton({required this.r});
  final TranslateResult r;

  @override
  Widget build(BuildContext context) => ValueListenableBuilder<bool>(
        valueListenable: Voice.instance.playing,
        builder: (_, playing, _) => Pressable(
          onTap: () => playing ? Voice.instance.stop() : speakResult(context, r),
          child: AnimatedContainer(
            duration: M.med,
            curve: M.out,
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            decoration: BoxDecoration(color: playing ? Colors.white : Colors.white.withValues(alpha: .18), borderRadius: BorderRadius.circular(999)),
            child: Row(mainAxisSize: MainAxisSize.min, children: [
              Icon(playing ? Icons.stop_rounded : Icons.volume_up_rounded, size: 18, color: playing ? C.teal800 : Colors.white),
              const SizedBox(width: 6),
              Text(playing ? 'หยุด' : 'ฟังเสียง', style: TextStyle(fontSize: 13, fontWeight: FontWeight.w700, color: playing ? C.teal800 : Colors.white)),
            ]),
          ),
        ),
      );
}

class _WordChip extends StatelessWidget {
  const _WordChip({required this.s, required this.minP, required this.index});
  final Segment s;
  final double minP;
  final int index;

  @override
  Widget build(BuildContext context) {
    final show = s.shows(minP);
    final color = statusColor(s.status);
    return TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: 1),
      duration: Duration(milliseconds: 380 + 70 * index.clamp(0, 10)),
      curve: M.spring,
      builder: (_, t, c) => Transform.scale(scale: 0.6 + 0.4 * t, child: Opacity(opacity: t.clamp(0, 1), child: c)),
      child: Pressable(
        onTap: () => _showSegment(context, s),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 9),
          decoration: BoxDecoration(
            color: s.accepted ? C.teal600 : Colors.white,
            borderRadius: BorderRadius.circular(999),
            border: Border.all(color: s.accepted ? C.teal600 : color.withValues(alpha: .6), width: 1.6),
          ),
          child: Row(mainAxisSize: MainAxisSize.min, children: [
            Text(show ? s.word : '[?]', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700, color: s.accepted ? Colors.white : C.ink)),
            if (!s.accepted) ...[
              const SizedBox(width: 6),
              Text('${(s.p * 100).round()}%', style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: color)),
            ],
          ]),
        ),
      ),
    );
  }

  static void _showSegment(BuildContext context, Segment s) {
    showModalBottomSheet<void>(
      context: context,
      builder: (_) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 24),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              Text(s.word.isEmpty ? '—' : s.word, style: head(28)),
              const SizedBox(width: 12),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                decoration: BoxDecoration(color: statusColor(s.status).withValues(alpha: .14), borderRadius: BorderRadius.circular(999)),
                child: Text(statusLabel[s.status] ?? s.status, style: TextStyle(color: statusColor(s.status), fontWeight: FontWeight.w700, fontSize: 13)),
              ),
            ]),
            const SizedBox(height: 14),
            _Bar(label: 'ความน่าจะเป็นที่ถูก', value: s.p),
            const SizedBox(height: 10),
            Text('ช่วงเวลา ${s.t0.toStringAsFixed(2)}–${s.t1.toStringAsFixed(2)} วินาที${s.kind == 'letter' ? ' · สะกดนิ้ว' : ''}',
                style: const TextStyle(color: C.ink3, fontSize: 13.5)),
            if (s.candidates.isNotEmpty) ...[
              const SizedBox(height: 18),
              const Caption('คำที่ใกล้เคียง'),
              Wrap(spacing: 8, runSpacing: 8, children: [
                for (final (i, c) in s.candidates.indexed)
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                    decoration: BoxDecoration(color: i == 0 ? C.teal100 : C.sand, borderRadius: BorderRadius.circular(12)),
                    child: Text('${i + 1}. $c', style: const TextStyle(fontWeight: FontWeight.w600)),
                  ),
              ]),
            ],
          ]),
        ),
      ),
    );
  }
}

class _Bar extends StatelessWidget {
  const _Bar({required this.label, required this.value});
  final String label;
  final double value;

  @override
  Widget build(BuildContext context) => Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Text(label, style: const TextStyle(color: C.ink2, fontSize: 13.5)),
          const Spacer(),
          Text('${(value * 100).round()}%', style: const TextStyle(fontWeight: FontWeight.w700)),
        ]),
        const SizedBox(height: 6),
        ClipRRect(
          borderRadius: BorderRadius.circular(99),
          child: TweenAnimationBuilder<double>(
            tween: Tween(begin: 0, end: value.clamp(0, 1)),
            duration: M.slow,
            curve: M.out,
            builder: (_, v, _) => LinearProgressIndicator(value: v, minHeight: 8, backgroundColor: C.teal100, color: C.teal600),
          ),
        ),
      ]);
}

class _Timeline extends StatelessWidget {
  const _Timeline({required this.r});
  final TranslateResult r;

  @override
  Widget build(BuildContext context) {
    final dur = r.durationS > 0.1 ? r.durationS : 0.1;
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Container(
        height: 14,
        decoration: BoxDecoration(color: C.teal100, borderRadius: BorderRadius.circular(99)),
        child: LayoutBuilder(
          builder: (_, box) => Stack(children: [
            for (final s in r.segments)
              Positioned(
                left: box.maxWidth * (s.t0 / dur).clamp(0, 1),
                width: (box.maxWidth * ((s.t1 - s.t0) / dur)).clamp(3, box.maxWidth),
                top: 0,
                bottom: 0,
                child: Container(decoration: BoxDecoration(color: statusColor(s.status), borderRadius: BorderRadius.circular(99))),
              ),
          ]),
        ),
      ),
      const SizedBox(height: 6),
      Row(children: [
        const Text('0 วิ', style: TextStyle(fontSize: 11.5, color: C.ink4)),
        const Spacer(),
        Text('${r.durationS.toStringAsFixed(1)} วิ', style: const TextStyle(fontSize: 11.5, color: C.ink4)),
      ]),
    ]);
  }
}

class _Details extends StatelessWidget {
  const _Details({required this.r});
  final TranslateResult r;

  @override
  Widget build(BuildContext context) {
    final items = <String>[
      if (r.provider != null) 'ภาษา: ${r.provider}',
      if (r.vocab.isNotEmpty) 'คลังคำ: ${r.vocab == 'conversation' ? 'บทสนทนา' : 'ทั้งหมด'}',
      if (r.mirrored) 'ถนัดซ้าย → สะท้อนเป็นขวา',
      if (r.totalMs > 0) 'ประมวลผล ${(r.totalMs / 1000).toStringAsFixed(1)} วิ',
      if (r.model.isNotEmpty) 'โมเดล ${r.model}',
      timeAgo(r.at),
    ];
    return Wrap(spacing: 14, runSpacing: 6, children: [for (final t in items) Text(t, style: const TextStyle(fontSize: 12.5, color: C.ink3))]);
  }
}
