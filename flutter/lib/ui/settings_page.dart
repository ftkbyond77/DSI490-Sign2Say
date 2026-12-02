import 'package:material_ui/material_ui.dart';

import '../core/api.dart';
import '../core/config.dart';
import '../core/edge.dart';
import '../core/engine.dart';
import '../core/theme.dart';
import 'widgets.dart';

void openSettings(BuildContext context) =>
    Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const SettingsPage()));

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late final TextEditingController _url = TextEditingController(text: AppScope.read(context).settings.serverUrl);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) AppScope.read(context).refreshStatus();
    });
  }

  @override
  void dispose() {
    _url.dispose();
    super.dispose();
  }

  void _saveUrl() {
    FocusScope.of(context).unfocus();
    final st = AppScope.read(context);
    st.update((s) => s.serverUrl = _url.text);
    _url.text = st.settings.serverUrl;
  }

  @override
  Widget build(BuildContext context) {
    final st = AppScope.of(context);
    final s = st.settings;
    return Scaffold(
      appBar: AppBar(title: const Text('ตั้งค่า')),
      body: ListView(padding: const EdgeInsets.fromLTRB(20, 4, 20, 40), children: [
        Entrance(
          child: _Section(title: 'เซิร์ฟเวอร์ (คลาวด์)', children: [
            TextField(
              controller: _url,
              keyboardType: TextInputType.url,
              autocorrect: false,
              onSubmitted: (_) => _saveUrl(),
              decoration: InputDecoration(
                labelText: 'ที่อยู่เซิร์ฟเวอร์',
                hintText: 'https://thaislm.example.com',
                suffixIcon: IconButton(icon: const Icon(Icons.check_rounded), onPressed: _saveUrl, tooltip: 'บันทึก'),
              ),
            ),
            const SizedBox(height: 6),
            Row(children: [
              TextButton(
                onPressed: () {
                  _url.text = AppConfig.defaultServer();
                  _saveUrl();
                },
                child: const Text('ใช้ค่าเริ่มต้น'),
              ),
              const Spacer(),
              TextButton.icon(
                onPressed: st.checking ? null : st.refreshStatus,
                icon: st.checking
                    ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                    : const Icon(Icons.wifi_tethering_rounded, size: 18),
                label: const Text('ทดสอบการเชื่อมต่อ'),
              ),
            ]),
            _ServiceRow(label: 'แปลภาษามือ', icon: Icons.sign_language_rounded, s: st.status?.sign, checking: st.checking),
            _ServiceRow(label: 'เสียงพูด', icon: Icons.record_voice_over_rounded, s: st.status?.voice, checking: st.checking),
            _ServiceRow(label: 'ข้อความ → ท่ามือ', icon: Icons.translate_rounded, s: st.status?.text2sign, checking: st.checking),
          ]),
        ),
        Entrance(
          index: 1,
          child: _Section(title: 'ผลการแปล', children: [
            const _Label('แสดงคำเมื่อมั่นใจอย่างน้อย', 'คำที่ต่ำกว่าเกณฑ์จะแสดงเป็น [?] และเว้นจังหวะในเสียงพูด'),
            SegmentedButton<double>(
              segments: const [
                ButtonSegment(value: 0.8, label: Text('80%')),
                ButtonSegment(value: 0.5, label: Text('50%')),
                ButtonSegment(value: 0.0, label: Text('ทุกคำ')),
              ],
              selected: {s.minP},
              showSelectedIcon: false,
              onSelectionChanged: (v) => st.update((x) => x.minP = v.first),
            ),
            const SizedBox(height: 16),
            const _Label('คลังคำ', null),
            SegmentedButton<String>(
              segments: const [ButtonSegment(value: 'conversation', label: Text('บทสนทนา')), ButtonSegment(value: 'full', label: Text('ทั้งหมด'))],
              selected: {s.vocab},
              showSelectedIcon: false,
              onSelectionChanged: (v) => st.update((x) => x.vocab = v.first),
            ),
            const SizedBox(height: 16),
            const _Label('ตัวอักษรสะกดนิ้ว', null),
            SegmentedButton<String>(
              segments: const [
                ButtonSegment(value: 'en', label: Text('A–Z')),
                ButtonSegment(value: 'th', label: Text('ก–ฮ')),
                ButtonSegment(value: 'both', label: Text('ทั้งคู่')),
                ButtonSegment(value: 'off', label: Text('ปิด')),
              ],
              selected: {s.alphabet},
              showSelectedIcon: false,
              onSelectionChanged: (v) => st.update((x) => x.alphabet = v.first),
            ),
            _Switch('เรียบเรียงประโยคด้วยภาษา (LLM)', 'ปิดเพื่อใช้กฎพื้นฐาน', s.llm, (v) => st.update((x) => x.llm = v)),
            _Switch('อ่านคำถามจากคิ้ว (ทดลอง)', 'ขมวดคิ้วตอนท้าย → คำถาม “ไหม”', s.faceQuestion, (v) => st.update((x) => x.faceQuestion = v)),
          ]),
        ),
        Entrance(
          index: 2,
          child: _Section(title: 'เสียงพูด', children: [
            SegmentedButton<String>(
              segments: const [
                ButtonSegment(value: 'male', label: Text('ชาย'), icon: Icon(Icons.man_rounded)),
                ButtonSegment(value: 'female', label: Text('หญิง'), icon: Icon(Icons.woman_rounded)),
              ],
              selected: {s.voice},
              showSelectedIcon: false,
              onSelectionChanged: (v) => st.update((x) => x.voice = v.first),
            ),
            _Switch('อ่านออกเสียงผลทันที', null, s.autoSpeak, (v) => st.update((x) => x.autoSpeak = v)),
          ]),
        ),
        Entrance(
          index: 3,
          child: _Section(title: 'กล้อง', children: [
            const _Label('กล้องที่เปิดก่อน', 'แอปตรวจหากล้องและความละเอียด/เฟรมเรตที่เครื่องรองรับให้อัตโนมัติ'),
            SegmentedButton<bool>(
              segments: const [ButtonSegment(value: true, label: Text('กล้องหน้า')), ButtonSegment(value: false, label: Text('กล้องหลัง'))],
              selected: {s.frontCamera},
              showSelectedIcon: false,
              onSelectionChanged: (v) => st.update((x) => x.frontCamera = v.first),
            ),
            const SizedBox(height: 12),
            _Label('ความยาวคลิปสูงสุด ${s.maxSeconds} วินาที', null),
            Slider(
              value: s.maxSeconds.toDouble(),
              min: 3,
              max: AppConfig.maxClipSeconds.toDouble(),
              divisions: AppConfig.maxClipSeconds - 3,
              activeColor: C.teal600,
              onChanged: (v) => st.update((x) => x.maxSeconds = v.round()),
            ),
            _Switch('นับถอยหลัง 3 วินาทีก่อนบันทึก', null, s.countdown, (v) => st.update((x) => x.countdown = v)),
          ]),
        ),
        if (Edge.supported)
          Entrance(
            index: 4,
            child: _Section(title: 'โหมดสด และการประมวลผลบนเครื่อง', children: [
              const _Label('จบประโยคเมื่อลดมือลง', 'คนที่ทำท่าทีละคำช้า ๆ ควรเลือกนานขึ้น'),
              SegmentedButton<int>(
                segments: const [
                  ButtonSegment(value: 900, label: Text('0.9 วิ')),
                  ButtonSegment(value: 1500, label: Text('1.5 วิ')),
                  ButtonSegment(value: 2500, label: Text('2.5 วิ')),
                ],
                selected: {s.endMs},
                showSelectedIcon: false,
                onSelectionChanged: (v) => st.update((x) => x.endMs = v.first),
              ),
              _Switch('แสดงคำระหว่างทำท่า', 'คำที่อ่านได้ขึ้นทันทีขณะยังทำท่าอยู่ (โหมดสด)', s.liveWords, (v) => st.update((x) => x.liveWords = v)),
              _Switch('ส่งคำขอล่วงหน้า', 'ส่งทันทีที่ลดมือ — ผลเหมือนเดิม แต่ได้เร็วขึ้น', s.earlyRequest, (v) => st.update((x) => x.earlyRequest = v)),
              const SizedBox(height: 8),
              const _Label('MediaPipe บนเครื่อง', 'อัตโนมัติ = ใช้ GPU เมื่อใช้งานได้ ไม่เช่นนั้นใช้ CPU'),
              SegmentedButton<String>(
                segments: const [
                  ButtonSegment(value: 'auto', label: Text('อัตโนมัติ')),
                  ButtonSegment(value: 'gpu', label: Text('GPU')),
                  ButtonSegment(value: 'cpu', label: Text('CPU')),
                ],
                selected: {s.edgeDelegate},
                showSelectedIcon: false,
                onSelectionChanged: (v) => st.update((x) => x                          // choosing again = try the GPU again (clears the crash guard's memory)
                  ..edgeDelegate = v.first
                  ..gpuFailedAt = 0
                  ..gpuTrialAt = 0),
              ),
              _Switch('วิดีโอจากคลัง: ให้เซิร์ฟเวอร์แยกจุดเสมอ',
                  s.edgeMsPerFrame > 0
                      ? 'เครื่องนี้อ่านได้ ${s.edgeMsPerFrame.round()} ms/เฟรม — ${s.edgeMsPerFrame <= SignEngine.serverMsPerFrame ? 'ปกติอ่านบนเครื่อง (เร็วกว่า)' : 'ช้ากว่าเซิร์ฟเวอร์: แอปส่งวิดีโอให้เซิร์ฟเวอร์อ่านเอง'}'
                      : 'ปิดไว้ = อ่านบนเครื่องเมื่อเครื่องเร็วพอ (วัดให้อัตโนมัติ)',
                  s.uploadOnServer,
                  (v) => st.update((x) => x.uploadOnServer = v)),
            ]),
          ),
        const SizedBox(height: 8),
        Center(
            child: Text(Edge.supported ? 'ThaiSLM Mobile · แยกจุดบนเครื่อง ส่งเฉพาะจุด landmark ไม่ส่งวิดีโอ' : 'ThaiSLM Mobile · ประมวลผลบนคลาวด์ ไม่เก็บวิดีโอไว้ในแอป',
                style: const TextStyle(color: C.ink4, fontSize: 12))),
      ]),
    );
  }
}

class _Section extends StatelessWidget {
  const _Section({required this.title, required this.children});
  final String title;
  final List<Widget> children;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(bottom: 16),
        child: SoftCard(
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Text(title, style: head(17)),
            const SizedBox(height: 14),
            ...children,
          ]),
        ),
      );
}

class _Label extends StatelessWidget {
  const _Label(this.title, this.sub);
  final String title;
  final String? sub;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(bottom: 8),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(title, style: const TextStyle(fontWeight: FontWeight.w600)),
          if (sub != null) Text(sub!, style: const TextStyle(fontSize: 12.5, color: C.ink3)),
        ]),
      );
}

class _Switch extends StatelessWidget {
  const _Switch(this.title, this.sub, this.value, this.onChanged);
  final String title;
  final String? sub;
  final bool value;
  final ValueChanged<bool> onChanged;

  @override
  Widget build(BuildContext context) => SwitchListTile(
        contentPadding: EdgeInsets.zero,
        title: Text(title, style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
        subtitle: sub == null ? null : Text(sub!, style: const TextStyle(fontSize: 12.5, color: C.ink3)),
        value: value,
        onChanged: onChanged,
      );
}

class _ServiceRow extends StatelessWidget {
  const _ServiceRow({required this.label, required this.icon, required this.s, required this.checking});
  final String label;
  final IconData icon;
  final ServiceState? s;
  final bool checking;

  @override
  Widget build(BuildContext context) {
    final c = s == null ? C.ink4 : s!.ok ? C.ok : s!.detail == 'กำลังเริ่ม' ? C.amber700 : C.rec;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(children: [
        Icon(icon, size: 20, color: C.teal600),
        const SizedBox(width: 12),
        Expanded(child: Text(label)),
        AnimatedSwitcher(
          duration: M.med,
          child: Row(key: ValueKey('${s?.ok}${s?.detail}'), mainAxisSize: MainAxisSize.min, children: [
            PulseDot(color: c, live: s?.ok ?? checking, size: 7),
            Text(s?.detail ?? (checking ? 'กำลังตรวจสอบ' : '—'), style: TextStyle(color: c, fontWeight: FontWeight.w600, fontSize: 13)),
          ]),
        ),
      ]),
    );
  }
}
