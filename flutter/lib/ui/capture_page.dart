import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

import '../core/config.dart';
import '../core/theme.dart';
import 'translate_page.dart';
import 'widgets.dart';

enum _Phase { starting, ready, countdown, recording, stopping, noCamera, denied, failed }

/// Full-screen camera: auto-detects the device's cameras and the best mode they support, records one sentence, sends it to the server.
///
/// Camera auto-detect (any phone / tablet / webcam):
///   * cameras are listed at run time; the front camera opens first (Settings can change it), a flip button appears when there are more;
///   * the mode is tried from best to safest — 720p at a fixed 30 fps (constant frame rate: the server reads the clip by frame index),
///     720p at the camera's own rate, then 480p — so a camera that cannot do one mode still opens;
///   * if recording at the fixed rate fails on a device, the camera reopens at its own rate and records once more;
///   * the picture is shown whole (not cropped) so what the user sees is what the server gets; the app is portrait-locked and the
///     capture orientation too, so every clip is upright.
class CapturePage extends StatefulWidget {
  const CapturePage({super.key});

  @override
  State<CapturePage> createState() => _CapturePageState();
}

class _CapturePageState extends State<CapturePage> with WidgetsBindingObserver {
  List<CameraDescription> _cams = const [];
  CameraController? _c;
  CameraDescription? _desc;
  int? _fps; // the fixed rate the open camera runs at, null = the camera's own
  _Phase _phase = _Phase.starting;
  String _error = '';
  int _count = 0;
  Timer? _timer;
  final Stopwatch _sw = Stopwatch();
  bool _hint = true;
  bool _busy = false;
  bool _away = false; // another page (the result) is on top: the camera is released
  int _gen = 0; // each open supersedes the previous one still initialising (e.g. after the permission dialog paused the app)

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _init();
    Future.delayed(const Duration(seconds: 6), () {
      if (mounted) setState(() => _hint = false);
    });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _timer?.cancel();
    _c?.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (kIsWeb) return;
    if (state == AppLifecycleState.inactive || state == AppLifecycleState.paused || state == AppLifecycleState.hidden) {
      _release(cancelRecording: true);
    } else if (state == AppLifecycleState.resumed && !_away && _c == null && _desc != null && _phase != _Phase.denied) {
      _open(_desc!);
    }
  }

  // ------------------------------------------------------------------ camera
  Future<void> _init() async {
    setState(() => _phase = _Phase.starting);
    try {
      _cams = await availableCameras();
    } on CameraException catch (e) {
      _fail(e);
      return;
    } catch (e) {
      setState(() {
        _phase = _Phase.noCamera;
        _error = '$e';
      });
      return;
    }
    if (!mounted) return;
    if (_cams.isEmpty) {
      setState(() => _phase = _Phase.noCamera);
      return;
    }
    final front = AppScope.read(context).settings.frontCamera;
    final want = front ? CameraLensDirection.front : CameraLensDirection.back;
    await _open(_cams.firstWhere((c) => c.lensDirection == want, orElse: () => _cams.first));
  }

  bool _isDenied(CameraException e) {
    final c = e.code.toLowerCase();
    return c.contains('denied') || c.contains('permission') || c.contains('notallowed');
  }

  void _fail(CameraException e) {
    if (!mounted) return;
    setState(() {
      _phase = _isDenied(e) ? _Phase.denied : _Phase.failed;
      _error = e.description ?? e.code;
    });
  }

  Future<void> _release({bool cancelRecording = false}) async {
    final c = _c;
    if (c == null) return;
    _timer?.cancel();
    if (cancelRecording && c.value.isRecordingVideo) {
      try {
        await c.stopVideoRecording();
      } catch (_) {}
    }
    _c = null;
    if (mounted) setState(() => _phase = _Phase.starting);
    await c.dispose();
  }

  /// Open [d] in the best mode it supports (see the class comment). [fixedFps] false = skip the fixed-rate modes.
  Future<bool> _open(CameraDescription d, {bool fixedFps = true}) async {
    _desc = d;
    final gen = ++_gen;
    await _release();
    if (!mounted) return false;
    setState(() => _phase = _Phase.starting);
    final tries = <(ResolutionPreset, int?)>[
      if (!kIsWeb && fixedFps) (ResolutionPreset.high, 30),
      (ResolutionPreset.high, null),
      (ResolutionPreset.medium, null),
    ];
    CameraException? last;
    for (final (preset, fps) in tries) {
      final c = CameraController(d, preset, enableAudio: false, fps: fps);
      try {
        await c.initialize();
        if (!kIsWeb) {
          try {
            await c.lockCaptureOrientation(DeviceOrientation.portraitUp);
          } catch (_) {}
          try {
            await c.prepareForVideoRecording();
          } catch (_) {}
        }
        if (!mounted || gen != _gen) {
          await c.dispose();
          return false;
        }
        setState(() {
          _c = c;
          _fps = fps;
          _phase = _Phase.ready;
        });
        return true;
      } on CameraException catch (e) {
        last = e;
        await c.dispose();
        if (gen != _gen) return false;
        if (_isDenied(e)) break;
      } catch (e) {
        last = CameraException('init', '$e');
        await c.dispose();
      }
    }
    if (last != null) _fail(last);
    return false;
  }

  Future<void> _flip() async {
    if (_cams.length < 2 || _busy || _phase != _Phase.ready) return;
    final cur = _desc;
    final i = cur == null ? 0 : _cams.indexOf(cur);
    var next = _cams[(i + 1) % _cams.length];
    if (cur != null) {
      next = _cams.firstWhere((c) => c.lensDirection != cur.lensDirection, orElse: () => next);
    }
    HapticFeedback.selectionClick();
    final st = AppScope.read(context);
    await _open(next);
    st.update((s) => s.frontCamera = next.lensDirection == CameraLensDirection.front);
  }

  // ------------------------------------------------------------------ recording
  Future<void> _onShutter() async {
    if (_busy) return;
    switch (_phase) {
      case _Phase.ready:
        if (AppScope.read(context).settings.countdown) {
          _startCountdown();
        } else {
          await _record();
        }
      case _Phase.countdown:
        _timer?.cancel();
        setState(() => _phase = _Phase.ready);
      case _Phase.recording:
        await _stop();
      default:
        break;
    }
  }

  void _startCountdown() {
    HapticFeedback.lightImpact();
    setState(() {
      _phase = _Phase.countdown;
      _count = 3;
      _hint = false;
    });
    _timer?.cancel();
    _timer = Timer.periodic(const Duration(seconds: 1), (t) {
      if (!mounted || _phase != _Phase.countdown) {
        t.cancel();
        return;
      }
      if (_count <= 1) {
        t.cancel();
        _record();
      } else {
        HapticFeedback.selectionClick();
        setState(() => _count--);
      }
    });
  }

  Future<void> _record({bool retried = false}) async {
    final c = _c;
    if (c == null || !c.value.isInitialized) return;
    _busy = true;
    try {
      await c.startVideoRecording();
    } on CameraException catch (e) {
      _busy = false;
      if (!retried && _fps != null && _desc != null) {
        // this device would not record at the fixed rate: reopen at the camera's own rate and try once more
        if (await _open(_desc!, fixedFps: false)) return _record(retried: true);
      }
      _snack('เริ่มบันทึกไม่ได้: ${e.description ?? e.code}');
      if (mounted) setState(() => _phase = _c == null ? _Phase.failed : _Phase.ready);
      return;
    }
    _busy = false;
    if (!mounted) return;
    HapticFeedback.mediumImpact();
    AppScope.read(context).api.warmVoice();
    _sw
      ..reset()
      ..start();
    setState(() {
      _phase = _Phase.recording;
      _hint = false;
    });
    final max = AppScope.read(context).settings.maxSeconds;
    _timer?.cancel();
    _timer = Timer.periodic(const Duration(milliseconds: 100), (t) {
      if (!mounted) return t.cancel();
      if (_sw.elapsedMilliseconds >= max * 1000) {
        t.cancel();
        _stop();
      } else {
        setState(() {});
      }
    });
  }

  Future<void> _stop() async {
    final c = _c;
    if (c == null || _phase != _Phase.recording) return;
    _timer?.cancel();
    _sw.stop();
    _busy = true;
    setState(() => _phase = _Phase.stopping);
    XFile? file;
    try {
      file = await c.stopVideoRecording();
    } on CameraException catch (e) {
      _snack('บันทึกไม่สำเร็จ: ${e.description ?? e.code}');
    }
    _busy = false;
    if (!mounted) return;
    HapticFeedback.mediumImpact();
    if (file == null) {
      setState(() => _phase = _Phase.ready);
      return;
    }
    if (_sw.elapsedMilliseconds < AppConfig.minClipMs) {
      setState(() => _phase = _Phase.ready);
      _snack('คลิปสั้นเกินไป — ทำท่าให้ครบประโยคแล้วค่อยกดหยุด');
      return;
    }
    await _send(file, 'camera');
  }

  Future<void> _pick() async {
    if (_busy || _phase == _Phase.recording || _phase == _Phase.countdown) return;
    try {
      final f = await ImagePicker().pickVideo(source: ImageSource.gallery, maxDuration: const Duration(seconds: 60));
      if (f != null && mounted) await _send(XFile(f.path, name: f.name, mimeType: f.mimeType), 'gallery');
    } catch (e) {
      _snack('เปิดคลังวิดีโอไม่ได้: $e');
    }
  }

  Future<void> _send(XFile file, String source) async {
    _away = true;
    final d = _desc;
    if (!kIsWeb) await _release(); // the camera is not needed while the result is on screen (battery, heat)
    if (!mounted) return;
    setState(() => _phase = _Phase.starting);
    await Navigator.of(context).push(MaterialPageRoute<String>(builder: (_) => TranslatePage(file: file, source: source)));
    _away = false;
    if (!mounted) return;
    if (_c == null && d != null) {
      await _open(d);
    } else if (_c != null) {
      setState(() => _phase = _Phase.ready);
    }
  }

  void _snack(String m) {
    if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(m)));
  }

  // ------------------------------------------------------------------ UI
  String get _modeLabel {
    final c = _c;
    if (c == null || !c.value.isInitialized) return '';
    final s = c.value.previewSize;
    final lines = s == null ? null : (s.width < s.height ? s.width : s.height).round();
    final lens = switch (_desc?.lensDirection) {
      CameraLensDirection.front => 'กล้องหน้า',
      CameraLensDirection.back => 'กล้องหลัง',
      _ => 'กล้อง',
    };
    return [lens, if (lines != null) '${lines}p', _fps != null ? '$_fps fps' : 'fps อัตโนมัติ'].join(' · ');
  }

  @override
  Widget build(BuildContext context) {
    final settings = AppScope.of(context).settings;
    final rec = _phase == _Phase.recording;
    final secs = _sw.elapsedMilliseconds / 1000;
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
                      border: Border.all(color: rec ? C.rec : Colors.transparent, width: 3),
                      borderRadius: BorderRadius.circular(30),
                    ),
                    child: Stack(fit: StackFit.expand, children: [
                      _preview(),
                      if (_phase == _Phase.ready && _hint) const _FramingGuide(),
                      Positioned(top: 12, left: 12, right: 12, child: _topBar(rec, secs, settings.maxSeconds)),
                      if (_phase == _Phase.countdown) _CountdownOverlay(n: _count),
                    ]),
                  ),
                ),
              ),
            ),
            _controls(rec, secs / settings.maxSeconds),
          ]),
        ),
      ),
    );
  }

  Widget _preview() {
    final c = _c;
    switch (_phase) {
      case _Phase.noCamera:
        return _CamMessage(icon: Icons.videocam_off_rounded, title: 'ไม่พบกล้องบนอุปกรณ์นี้', body: 'เลือกวิดีโอจากคลังแทนได้', onRetry: _init, onPick: _pick);
      case _Phase.denied:
        return _CamMessage(
            icon: Icons.no_photography_rounded,
            title: 'ยังไม่ได้อนุญาตให้ใช้กล้อง',
            body: 'เปิดสิทธิ์กล้องให้แอปในการตั้งค่าของเครื่อง แล้วกดลองอีกครั้ง',
            onRetry: _init,
            onPick: _pick);
      case _Phase.failed:
        return _CamMessage(icon: Icons.error_outline_rounded, title: 'เปิดกล้องไม่ได้', body: _error, onRetry: _init, onPick: _pick);
      default:
        break;
    }
    if (c == null || !c.value.isInitialized) {
      return const Center(child: SizedBox(width: 34, height: 34, child: CircularProgressIndicator(color: C.teal300, strokeWidth: 3)));
    }
    final ar = c.value.aspectRatio; // the sensor's landscape ratio; portrait-locked phones show it upright
    final shown = kIsWeb ? ar : 1 / ar;
    return Center(child: AspectRatio(aspectRatio: shown, child: CameraPreview(c)));
  }

  Widget _glassBtn(IconData i, VoidCallback? onTap, String tip) => Tooltip(
        message: tip,
        child: Pressable(
          onTap: onTap,
          child: Container(
            width: 44,
            height: 44,
            decoration: BoxDecoration(color: Colors.black.withValues(alpha: .38), borderRadius: BorderRadius.circular(15), border: Border.all(color: Colors.white24)),
            child: Icon(i, color: Colors.white, size: 22),
          ),
        ),
      );

  Widget _topBar(bool rec, double secs, int max) => Row(children: [
        _glassBtn(Icons.close_rounded, rec ? null : () => Navigator.of(context).maybePop(), 'ปิด'),
        const Spacer(),
        AnimatedSwitcher(
          duration: M.med,
          child: rec
              ? Container(
                  key: const ValueKey('rec'),
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                  decoration: BoxDecoration(color: C.rec, borderRadius: BorderRadius.circular(999)),
                  child: Row(mainAxisSize: MainAxisSize.min, children: [
                    const PulseDot(color: Colors.white, size: 7),
                    Text('${_mmss(secs)} / ${_mmss(max.toDouble())}',
                        style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w700, fontFeatures: [FontFeature.tabularFigures()])),
                  ]),
                )
              : _modeLabel.isEmpty
                  ? const SizedBox.shrink()
                  : Container(
                      key: const ValueKey('mode'),
                      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                      decoration: BoxDecoration(color: Colors.black.withValues(alpha: .38), borderRadius: BorderRadius.circular(999)),
                      child: Text(_modeLabel, style: const TextStyle(color: Colors.white, fontSize: 12.5, fontWeight: FontWeight.w600)),
                    ),
        ),
        const Spacer(),
        Opacity(
          opacity: _cams.length > 1 && !rec ? 1 : 0.0,
          child: _glassBtn(Icons.cameraswitch_rounded, _cams.length > 1 && !rec ? _flip : null, 'สลับกล้อง'),
        ),
      ]);

  Widget _controls(bool rec, double frac) => Padding(
        padding: const EdgeInsets.fromLTRB(28, 16, 28, 18),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          AnimatedSwitcher(
            duration: M.med,
            child: Text(
              switch (_phase) {
                _Phase.recording => 'ทำภาษามือให้จบประโยค แล้วแตะเพื่อหยุด',
                _Phase.countdown => 'เตรียมตัว… แตะเพื่อยกเลิก',
                _Phase.stopping => 'กำลังบันทึก…',
                _Phase.ready => 'แตะเพื่อเริ่มบันทึกประโยค',
                _ => ' ',
              },
              key: ValueKey(_phase),
              style: const TextStyle(color: Colors.white70, fontSize: 14),
            ),
          ),
          const SizedBox(height: 14),
          Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
            _sideBtn(Icons.video_library_rounded, 'คลังวิดีโอ', rec ? null : _pick),
            _Shutter(phase: _phase, frac: frac, onTap: _onShutter),
            _sideBtn(Icons.tune_rounded, 'ตั้งค่า', rec ? null : () => showQuickSettings(context)),
          ]),
        ]),
      );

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

  static String _mmss(double s) => '${(s ~/ 60).toString().padLeft(2, '0')}:${(s.floor() % 60).toString().padLeft(2, '0')}';
}

/// Record button: a white ring; the core morphs from a red circle to a rounded square while recording, the ring fills with the time used.
class _Shutter extends StatelessWidget {
  const _Shutter({required this.phase, required this.frac, required this.onTap});
  final _Phase phase;
  final double frac;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final rec = phase == _Phase.recording;
    final enabled = phase == _Phase.ready || phase == _Phase.recording || phase == _Phase.countdown;
    return Semantics(
      button: true,
      label: rec ? 'หยุดบันทึก' : 'เริ่มบันทึก',
      child: Pressable(
        onTap: enabled ? onTap : null,
        scale: .9,
        child: SizedBox(
          width: 88,
          height: 88,
          child: Stack(alignment: Alignment.center, children: [
            SizedBox.expand(
              child: CircularProgressIndicator(
                value: rec ? frac.clamp(0, 1) : 1,
                strokeWidth: 5,
                color: rec ? C.rec : Colors.white.withValues(alpha: enabled ? 1 : .35),
                backgroundColor: rec ? Colors.white24 : Colors.transparent,
              ),
            ),
            AnimatedContainer(
              duration: M.med,
              curve: M.spring,
              width: rec ? 34 : 66,
              height: rec ? 34 : 66,
              decoration: BoxDecoration(
                color: phase == _Phase.stopping || !enabled ? C.ink4.withValues(alpha: .5) : C.rec,
                borderRadius: BorderRadius.circular(rec ? 10 : 40),
              ),
              child: phase == _Phase.stopping
                  ? const Padding(padding: EdgeInsets.all(18), child: CircularProgressIndicator(color: Colors.white, strokeWidth: 3))
                  : null,
            ),
          ]),
        ),
      ),
    );
  }
}

class _CountdownOverlay extends StatelessWidget {
  const _CountdownOverlay({required this.n});
  final int n;

  @override
  Widget build(BuildContext context) => ColoredBox(
        color: Colors.black.withValues(alpha: .35),
        child: Center(
          child: AnimatedSwitcher(
            duration: const Duration(milliseconds: 420),
            transitionBuilder: (c, a) => ScaleTransition(scale: Tween(begin: 1.8, end: 1.0).animate(CurvedAnimation(parent: a, curve: M.out)), child: FadeTransition(opacity: a, child: c)),
            child: Text('$n', key: ValueKey(n), style: head(120, c: Colors.white, w: FontWeight.w800)),
          ),
        ),
      );
}

/// A soft frame + tip: the whole upper body and both hands in view (what the sign model needs).
class _FramingGuide extends StatelessWidget {
  const _FramingGuide();

  @override
  Widget build(BuildContext context) => IgnorePointer(
        child: Entrance(
          child: Stack(children: [
            Positioned.fill(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(36, 80, 36, 70),
                child: DecoratedBox(
                  decoration: BoxDecoration(border: Border.all(color: Colors.white.withValues(alpha: .55), width: 2), borderRadius: BorderRadius.circular(28)),
                ),
              ),
            ),
            Positioned(
              left: 0,
              right: 0,
              bottom: 22,
              child: Center(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                  decoration: BoxDecoration(color: Colors.black.withValues(alpha: .45), borderRadius: BorderRadius.circular(999)),
                  child: const Text('ให้เห็นศีรษะถึงเอว และมือทั้งสองข้าง', style: TextStyle(color: Colors.white, fontSize: 13.5, fontWeight: FontWeight.w600)),
                ),
              ),
            ),
          ]),
        ),
      );
}

class _CamMessage extends StatelessWidget {
  const _CamMessage({required this.icon, required this.title, required this.body, required this.onRetry, required this.onPick});
  final IconData icon;
  final String title, body;
  final VoidCallback onRetry, onPick;

  @override
  Widget build(BuildContext context) => Center(
        child: Padding(
          padding: const EdgeInsets.all(28),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Icon(icon, color: C.teal300, size: 54),
            const SizedBox(height: 14),
            Text(title, textAlign: TextAlign.center, style: head(19, c: Colors.white)),
            const SizedBox(height: 8),
            Text(body, textAlign: TextAlign.center, style: const TextStyle(color: Colors.white70)),
            const SizedBox(height: 20),
            Wrap(spacing: 10, runSpacing: 10, alignment: WrapAlignment.center, children: [
              OutlinedButton(
                onPressed: onRetry,
                style: OutlinedButton.styleFrom(foregroundColor: Colors.white, side: const BorderSide(color: Colors.white38)),
                child: const Text('ลองอีกครั้ง'),
              ),
              FilledButton.icon(
                onPressed: onPick,
                style: FilledButton.styleFrom(backgroundColor: C.teal600),
                icon: const Icon(Icons.video_library_rounded),
                label: const Text('เลือกวิดีโอ'),
              ),
            ]),
          ]),
        ),
      );
}

/// The options a signer changes most, without leaving the camera.
Future<void> showQuickSettings(BuildContext context) => showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (ctx) {
        final st = AppScope.of(ctx);
        final s = st.settings;
        return SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(22, 0, 22, 22),
            child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('ตั้งค่าด่วน', style: head(20)),
              const SizedBox(height: 16),
              const Caption('เสียงพูด'),
              SegmentedButton<String>(
                segments: const [ButtonSegment(value: 'male', label: Text('ชาย')), ButtonSegment(value: 'female', label: Text('หญิง'))],
                selected: {s.voice},
                showSelectedIcon: false,
                onSelectionChanged: (v) => st.update((x) => x.voice = v.first),
              ),
              const SizedBox(height: 14),
              const Caption('แสดงคำเมื่อมั่นใจอย่างน้อย'),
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
              const SizedBox(height: 14),
              Caption('ความยาวคลิปสูงสุด ${s.maxSeconds} วินาที'),
              Slider(
                value: s.maxSeconds.toDouble(),
                min: 3,
                max: AppConfig.maxClipSeconds.toDouble(),
                divisions: AppConfig.maxClipSeconds - 3,
                activeColor: C.teal600,
                onChanged: (v) => st.update((x) => x.maxSeconds = v.round()),
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('นับถอยหลัง 3 วินาทีก่อนบันทึก'),
                value: s.countdown,
                onChanged: (v) => st.update((x) => x.countdown = v),
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('อ่านออกเสียงผลทันที'),
                value: s.autoSpeak,
                onChanged: (v) => st.update((x) => x.autoSpeak = v),
              ),
            ]),
          ),
        );
      },
    );
