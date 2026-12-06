import 'dart:async';

import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import 'package:flutter/foundation.dart' show kIsWeb;

import '../core/edge.dart';
import '../core/engine.dart';
import '../core/models.dart';
import '../core/theme.dart';
import 'capture_page.dart' show showQuickSettings;
import 'landmark_overlay.dart';
import 'result_view.dart';
import 'translate_page.dart';
import 'widgets.dart';

/// The camera screen of the Android app (hybrid edge–cloud): MediaPipe runs on the phone, only landmarks go to the server.
/// Three ways to translate, the same as the web:
///   * สด (live): sign whenever you like — a raised hand starts a sentence, hands down ends it; words appear while signing;
///   * เริ่ม–หยุด (start–stop): press to start, press to stop — the landmarks are already extracted, the answer comes right after;
///   * คลังวิดีโอ (upload): a video from the phone, read on the phone.
class SignCameraPage extends StatefulWidget {
  const SignCameraPage({super.key, this.replay});

  /// A video played through the camera path instead of the camera (tests / demos) — see main.dart THAISLM_REPLAY.
  final String? replay;

  @override
  State<SignCameraPage> createState() => _SignCameraPageState();
}

class _SignCameraPageState extends State<SignCameraPage> with WidgetsBindingObserver {
  late final SignEngine _e;
  bool _front = true;
  bool _away = false;
  bool _opening = false;
  TranslateResult? _shown;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final st = AppScope.read(context);
    _e = SignEngine(st)
      ..mode = st.settings.cameraMode == 'manual' ? EngineMode.manual : EngineMode.live
      ..onResult = (r) {
        if (mounted) setState(() => _shown = r);
        HapticFeedback.mediumImpact();
      };
    _front = st.settings.frontCamera;
    _e.addListener(_changed);
    _open();
  }

  void _changed() {
    if (mounted) setState(() {});
  }

  Future<void> _open() async {
    if (_opening) return;
    _opening = true;
    try {
      await _e.open(front: _front, replay: widget.replay);
    } finally {
      _opening = false;
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused || state == AppLifecycleState.hidden) {
      _e.close(); // battery, heat, privacy: no camera in the background
    } else if (state == AppLifecycleState.resumed && !_away && _e.status == EngineStatus.idle) {
      _open();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _e.removeListener(_changed);
    _e.dispose();
    super.dispose();
  }

  // ------------------------------------------------------------------ actions
  void _setMode(EngineMode m) {
    HapticFeedback.selectionClick();
    _e.setMode(m);
    AppScope.read(context).update((s) => s.cameraMode = m == EngineMode.manual ? 'manual' : 'live');
  }

  Future<void> _shutter() async {
    if (_e.mode != EngineMode.manual) return;
    if (_e.status == EngineStatus.recording) {
      HapticFeedback.mediumImpact();
      await _e.stopRec();
    } else if (_e.status == EngineStatus.camera) {
      HapticFeedback.lightImpact();
      _e.startRec();
    }
  }

  Future<void> _flip() async {
    if (_e.status == EngineStatus.recording) return;
    HapticFeedback.selectionClick();
    _front = !_front;
    AppScope.read(context).update((s) => s.frontCamera = _front);
    await _open();
  }

  Future<void> _pick() async {
    if (_e.status == EngineStatus.recording) return;
    XFile? f;
    try {
      final x = await ImagePicker().pickVideo(source: ImageSource.gallery, maxDuration: const Duration(seconds: 60));
      if (x != null) f = XFile(x.path, name: x.name, mimeType: x.mimeType);
    } catch (e) {
      _snack('เปิดคลังวิดีโอไม่ได้: $e');
    }
    if (f == null || !mounted) return;
    final file = f;
    _away = true;
    await _e.close(); // the camera is not needed while the file is read (MediaPipe has the phone to itself)
    if (!mounted) return;
    await Navigator.of(context).push(MaterialPageRoute<String>(
        builder: (_) => !_e.uploadOnPhone
            ? TranslatePage(file: file, source: 'gallery')
            : TranslatePage(job: () => _e.translateFile(file.path), source: 'gallery')));
    _away = false;
    if (mounted) await _open();
  }

  void _openResult(TranslateResult r) {
    Navigator.of(context).push(MaterialPageRoute<void>(
        builder: (_) => Scaffold(appBar: AppBar(title: const Text('ผลการแปล')), body: ResultView(r: r))));
  }

  void _snack(String m) {
    if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(m)));
  }

  // ------------------------------------------------------------------ UI
  @override
  Widget build(BuildContext context) {
    final rec = _e.status == EngineStatus.recording;
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.light,
      child: Scaffold(
        backgroundColor: const Color(0xFF021F1F),
        body: SafeArea(
          child: Column(children: [
            Expanded(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(10, 6, 10, 0),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(30),
                  child: AnimatedContainer(
                    duration: M.med,
                    decoration: BoxDecoration(
                      color: Colors.black,
                      border: Border.all(
                          color: rec
                              ? C.rec
                              : _e.liveState == LiveState.signing
                                  ? C.teal300
                                  : Colors.transparent,
                          width: 3),
                      borderRadius: BorderRadius.circular(30),
                    ),
                    child: Stack(fit: StackFit.expand, children: [
                      _preview(),
                      Positioned(top: 12, left: 12, right: 12, child: _topBar(rec)),
                      Positioned(left: 12, right: 12, bottom: 12, child: _bottomOverlay()),
                    ]),
                  ),
                ),
              ),
            ),
            _controls(rec),
          ]),
        ),
      ),
    );
  }

  Widget _preview() {
    final tex = _e.texture;
    if (_e.error.isNotEmpty && tex == null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            const Icon(Icons.error_outline_rounded, color: Colors.white70, size: 44),
            const SizedBox(height: 12),
            Text(_e.error, textAlign: TextAlign.center, style: const TextStyle(color: Colors.white)),
            const SizedBox(height: 16),
            FilledButton(onPressed: _open, child: const Text('ลองอีกครั้ง')),
          ]),
        ),
      );
    }
    if (tex == null || _e.width == 0) {
      return const Center(
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          SizedBox(width: 34, height: 34, child: CircularProgressIndicator(color: C.teal300, strokeWidth: 3)),
          SizedBox(height: 14),
          Text('กำลังเปิดกล้องและ MediaPipe บนเครื่อง…', style: TextStyle(color: Colors.white70)),
        ]),
      );
    }
    // the preview is the analysed picture; the landmarks / face box / expression are painted on top in the same box (the website's look).
    // The front camera is shown as a mirror (as every selfie view): the picture (web: by CSS) and the overlay alike.
    final mirror = _front && widget.replay == null;
    Widget flip(bool on, Widget child) => Transform(alignment: Alignment.center, transform: Matrix4.diagonal3Values(on ? -1 : 1, 1, 1), child: child);
    return Center(
      child: AspectRatio(
        aspectRatio: _e.width / _e.height,
        child: Stack(fit: StackFit.expand, children: [
          flip(mirror && !kIsWeb, Edge.preview(tex)),
          IgnorePointer(
            child: RepaintBoundary(
              child: flip(
                  mirror,
                  ValueListenableBuilder<LmFrame?>(            // repaints on every frame; the rest of the screen ≤ 4× a second
                    valueListenable: _e.frameListenable,
                    builder: (_, f, _) => LandmarkOverlay(
                      frame: f,
                      active: _e.status == EngineStatus.recording || _e.liveState == LiveState.signing,
                      expression: _e.expression,
                      confidence: _e.expressionConf,
                      mirrored: mirror,
                    ),
                  )),
            ),
          ),
        ]),
      ),
    );
  }

  Widget _glass(Widget child, {EdgeInsets pad = const EdgeInsets.symmetric(horizontal: 12, vertical: 8), Color? color}) => Container(
        padding: pad,
        decoration: BoxDecoration(color: color ?? Colors.black.withValues(alpha: .42), borderRadius: BorderRadius.circular(999)),
        child: child,
      );

  Widget _glassBtn(IconData i, VoidCallback? onTap, String tip) => Tooltip(
        message: tip,
        child: Pressable(
          onTap: onTap,
          child: Container(
            width: 44,
            height: 44,
            decoration: BoxDecoration(color: Colors.black.withValues(alpha: .38), borderRadius: BorderRadius.circular(15), border: Border.all(color: Colors.white24)),
            child: Icon(i, color: onTap == null ? Colors.white30 : Colors.white, size: 22),
          ),
        ),
      );

  Widget _topBar(bool rec) {
    final info = [
      if (_e.delegate.isNotEmpty) 'MediaPipe ${_e.delegate}',
      if (_e.fps > 0) '${_e.fps} fps',
      if (_e.frameMs > 0) '${_e.frameMs.round()} ms',
      if (_e.width > 0) '${_e.width}×${_e.height}',
    ].join(' · ');
    return Row(children: [
      _glassBtn(Icons.close_rounded, rec ? null : () => Navigator.of(context).maybePop(), 'ปิด'),
      const Spacer(),
      if (rec)
        _glass(Row(mainAxisSize: MainAxisSize.min, children: [
          const PulseDot(color: Colors.white, size: 7),
          Text('${(_e.nFrames)} เฟรม', style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w700)),
        ]), color: C.rec)
      else if (info.isNotEmpty)
        _glass(Text(info, style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w600))),
      const Spacer(),
      _glassBtn(Icons.cameraswitch_rounded, rec || widget.replay != null ? null : _flip, 'สลับกล้อง'),
    ]);
  }

  Widget _bottomOverlay() {
    final chips = <Widget>[];
    // measured (scripts/latency_opt/mobile_bench.py fps; 19 clips): ~15 fps keeps the pooled WER (0.32–0.33 vs 0.37) but changes words on 3–4
    // clips, ~10 fps raises it to 0.40 and changes 6 → warn below 15
    if (_e.fps > 0 && _e.fps < 15 && _e.status != EngineStatus.loading) {
      chips.add(_glass(Text('เครื่องอ่านได้ ${_e.fps} fps — ช้ากว่าที่แนะนำ (15+) ความแม่นยำอาจลดลง', style: const TextStyle(color: C.amber300, fontSize: 12.5))));
    }
    if (_e.noBody) {
      chips.add(_glass(const Text('ไม่เห็นตัว — ถอยให้กล้องเห็นตั้งแต่ศีรษะถึงเอว และมีแสงพอ', style: TextStyle(color: C.amber300, fontSize: 12.5))));
    }
    final f = _e.frame;
    if (f != null) {                                                     // what MediaPipe sees right now (the website's "seen" row)
      Widget seen(String label, bool on) => Padding(
            padding: const EdgeInsets.only(right: 10),
            child: Row(mainAxisSize: MainAxisSize.min, children: [
              Icon(on ? Icons.check_circle_rounded : Icons.radio_button_unchecked_rounded, size: 14, color: on ? const Color(0xFFF97316) : Colors.white38),
              const SizedBox(width: 3),
              Text(label, style: TextStyle(color: on ? Colors.white : Colors.white54, fontSize: 12)),
            ]),
          );
      chips.add(_glass(Row(mainAxisSize: MainAxisSize.min, children: [
        seen('ตัว', f.pose.length == 33), seen('มือซ้าย', f.lh.length == 21), seen('มือขวา', f.rh.length == 21), seen('หน้า', f.face.length == 68),
      ])));
    }
    if (_e.framingClose) chips.add(_glass(const Text('ใกล้กล้องเกินไป — ถอยออกเล็กน้อย', style: TextStyle(color: C.amber300, fontSize: 12.5))));
    if (_e.handsLost && _e.liveState == LiveState.signing) chips.add(_glass(const Text('มองไม่เห็นมือ', style: TextStyle(color: C.amber300, fontSize: 12.5))));
    final w = _e.liveWords;
    final words = <Widget>[
      if (w != null)
        for (final x in [...w.confirmed.where((x) => x.status != 'transition'), ...w.partial.where((x) => x.status != 'transition')])
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
            decoration: BoxDecoration(
              color: w.partial.contains(x) ? Colors.white.withValues(alpha: .18) : C.teal600,
              borderRadius: BorderRadius.circular(10),
            ),
            child: Text(x.status == 'accepted' || x.p >= AppScope.of(context).settings.minP ? x.word : '[?]',
                style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w700, fontSize: 15)),
          ),
    ];
    return Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
      if (words.isNotEmpty) Padding(padding: const EdgeInsets.only(bottom: 8), child: Wrap(spacing: 6, runSpacing: 6, children: words)),
      if (chips.isNotEmpty) Wrap(spacing: 6, runSpacing: 6, children: chips),
    ]);
  }

  String get _hint {
    if (_e.error.isNotEmpty) return _e.error;
    if (_e.progress != null) return 'กำลังแปล…';
    if (_e.mode == EngineMode.manual) {
      return switch (_e.status) {
        EngineStatus.recording => 'ทำภาษามือให้จบประโยค แล้วแตะเพื่อหยุด',
        EngineStatus.processing => 'กำลังแปล…',
        EngineStatus.camera => 'แตะเพื่อเริ่ม',
        _ => ' ',
      };
    }
    if (_e.liveNote.isNotEmpty) return _e.liveNote;
    return switch (_e.liveState) {
      LiveState.waiting => 'ยกมือขึ้นเพื่อเริ่มประโยค · ลดมือลงเมื่อจบ',
      LiveState.signing => 'กำลังอ่านท่า…',
      LiveState.processing => 'กำลังแปล…',
    };
  }

  Widget _controls(bool rec) {
    final r = _shown;
    final st = AppScope.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 14),
      child: Column(mainAxisSize: MainAxisSize.min, children: [
        if (r != null) _ResultStrip(r: r, minP: st.settings.minP, speaking: _e.speaking.isNotEmpty, onOpen: () => _openResult(r)),
        AnimatedSwitcher(
          duration: M.med,
          child: Text(_hint, key: ValueKey(_hint), textAlign: TextAlign.center, style: const TextStyle(color: Colors.white70, fontSize: 14)),
        ),
        const SizedBox(height: 10),
        SegmentedButton<EngineMode>(
          style: ButtonStyle(
            foregroundColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? C.teal800 : Colors.white),
            backgroundColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? Colors.white : Colors.white10),
          ),
          segments: const [
            ButtonSegment(value: EngineMode.live, label: Text('สด'), icon: Icon(Icons.bolt_rounded)),
            ButtonSegment(value: EngineMode.manual, label: Text('เริ่ม–หยุด'), icon: Icon(Icons.fiber_manual_record_rounded)),
          ],
          selected: {_e.mode},
          showSelectedIcon: false,
          onSelectionChanged: rec ? null : (v) => _setMode(v.first),
        ),
        const SizedBox(height: 12),
        Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
          _sideBtn(Icons.video_library_rounded, 'คลังวิดีโอ', rec ? null : _pick),
          _Shutter(
            live: _e.mode == EngineMode.live,
            rec: rec,
            busy: _e.status == EngineStatus.processing || _e.liveState == LiveState.processing,
            signing: _e.liveState == LiveState.signing,
            ready: _e.status == EngineStatus.camera || rec,
            onTap: _shutter,
          ),
          _sideBtn(Icons.tune_rounded, 'ตั้งค่า', rec ? null : () => showQuickSettings(context)),
        ]),
      ]),
    );
  }

  Widget _sideBtn(IconData i, String label, VoidCallback? onTap) => AnimatedOpacity(
        duration: M.med,
        opacity: onTap == null ? .3 : 1,
        child: Pressable(
          onTap: onTap,
          child: SizedBox(
            width: 72,
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              Container(
                width: 52,
                height: 52,
                decoration: BoxDecoration(color: Colors.white.withValues(alpha: .1), borderRadius: BorderRadius.circular(18)),
                child: Icon(i, color: Colors.white),
              ),
              const SizedBox(height: 6),
              Text(label, style: const TextStyle(color: Colors.white70, fontSize: 12)),
            ]),
          ),
        ),
      );
}

/// The last result under the camera: the sentence the screen shows (web display rules) — tap for the full result.
class _ResultStrip extends StatelessWidget {
  const _ResultStrip({required this.r, required this.minP, required this.speaking, required this.onOpen});
  final TranslateResult r;
  final double minP;
  final bool speaking;
  final VoidCallback onOpen;

  @override
  Widget build(BuildContext context) {
    final s = r.shown(minP);
    return Pressable(
      onTap: onOpen,
      child: Container(
        margin: const EdgeInsets.only(bottom: 10),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
        decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(18)),
        child: Row(children: [
          Icon(speaking ? Icons.volume_up_rounded : Icons.subject_rounded, color: C.teal700),
          const SizedBox(width: 10),
          Expanded(
            child: Text(s.text.isEmpty ? 'ไม่พบคำที่อ่านได้' : s.text,
                maxLines: 2, overflow: TextOverflow.ellipsis, style: head(17, c: s.tentative ? C.ink2 : C.ink)),
          ),
          const Icon(Icons.chevron_right_rounded, color: C.ink4),
        ]),
      ),
    );
  }
}

/// Start–stop: the record button. Live: an indicator (listening / reading / translating) — live needs no button.
class _Shutter extends StatelessWidget {
  const _Shutter({required this.live, required this.rec, required this.busy, required this.signing, required this.ready, required this.onTap});
  final bool live, rec, busy, signing, ready;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final core = live
        ? Icon(busy ? Icons.hourglass_top_rounded : signing ? Icons.sign_language_rounded : Icons.back_hand_outlined,
            color: Colors.white, size: 36)
        : AnimatedContainer(
            duration: M.med,
            curve: M.out,
            width: rec ? 34 : 64,
            height: rec ? 34 : 64,
            decoration: BoxDecoration(color: C.rec, borderRadius: BorderRadius.circular(rec ? 9 : 40)),
          );
    return Semantics(
      button: !live,
      label: live ? 'โหมดสด' : rec ? 'หยุดและแปล' : 'เริ่มบันทึก',
      child: Pressable(
        onTap: !live && ready && !busy ? onTap : null,
        scale: .9,
        child: SizedBox(
          width: 88,
          height: 88,
          child: Stack(alignment: Alignment.center, children: [
            SizedBox.expand(
              child: CircularProgressIndicator(
                value: busy ? null : 1,
                strokeWidth: 5,
                color: live && signing ? C.teal300 : Colors.white,
                backgroundColor: Colors.white24,
              ),
            ),
            Container(
              width: 74,
              height: 74,
              alignment: Alignment.center,
              decoration: BoxDecoration(shape: BoxShape.circle, color: live ? (signing ? C.teal600 : Colors.white10) : Colors.transparent),
              child: core,
            ),
          ]),
        ),
      ),
    );
  }
}
