import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import '../core/edge.dart';
import '../core/engine.dart';
import '../core/models.dart';
import 'widgets.dart';

/// Developer benchmark (opens only when `bench/run.json` is in the app's private folder; scripts/latency_opt/mobile_bench.py reads the output).
/// Every video in `<app external files>/bench/in` goes through the three phone modes against the configured server:
///   upload   — Edge.extractFile + the landmark request (the landmarks are saved for the parity check: `bench/out/<name>.json`)
///   manual   — the clip replayed through the CAMERA path (real time), Start at its first frame, Stop at its last
///   live     — the clip replayed through the camera path in live mode (hands up / down cut the sentence)
/// → bench/out/summary.json (one row per clip and mode: the engine's latency marks, sizes, words).
class BenchPage extends StatefulWidget {
  const BenchPage({super.key, required this.job});

  /// run.json: {"modes": "upload,manual,live", "delegate"?: "auto|cpu|gpu", "maxFps"?: 0}
  final Map<String, dynamic> job;

  /// The run request, consumed (deleted) so the next normal start is the app; null when there is none (always on non-Android).
  static Future<Map<String, dynamic>?> request() async {
    if (kIsWeb || !Edge.supported) return null;
    try {
      final root = await getExternalStorageDirectory();
      final f = File('${root?.path}/bench/run.json');
      if (root == null || !f.existsSync()) return null;
      final j = jsonDecode(await f.readAsString());
      await f.delete();
      return j is Map<String, dynamic> ? j : <String, dynamic>{};
    } catch (_) {
      return null;
    }
  }
  @override
  State<BenchPage> createState() => _BenchPageState();
}

class _BenchPageState extends State<BenchPage> {
  final List<String> _log = [];

  /// adb (the shell user) can read only files the app makes world-readable (scoped storage: the app owns what it writes).
  Future<void> _write(String path, String text) async {
    await File(path).writeAsString(text);
    try {
      await Process.run('chmod', ['666', path]);
    } catch (_) {}
  }
  void _say(String m) {
    debugPrint('[bench] $m');
    if (mounted) setState(() => _log.add(m));
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _run());
  }

  Future<void> _run() async {
    final st = AppScope.read(context);
    final root = await getExternalStorageDirectory();
    if (root == null) return _say('no external storage');
    // the output folder is made by adb (shell-owned): the shell user can read back what the app writes there
    final inDir = Directory('${root.path}/bench/in'), out = Directory('${root.path}/bench/${widget.job['out'] ?? 'out'}');
    await out.create(recursive: true);
    final files = inDir.existsSync() ? (inDir.listSync().whereType<File>().toList()..sort((a, b) => a.path.compareTo(b.path))) : <File>[];
    final modes = '${widget.job['modes'] ?? 'upload,manual,live'}';
    if (widget.job['delegate'] is String) st.settings.edgeDelegate = widget.job['delegate'] as String;
    if (widget.job['maxFps'] is int) st.settings.edgeMaxFps = widget.job['maxFps'] as int;
    final tag = '${widget.job['tag'] ?? 'run'}';
    _say('${files.length} clips · modes $modes · server ${st.settings.serverUrl} · delegate ${st.settings.edgeDelegate}');
    final rows = <Map<String, Object?>>[];
    final eng = SignEngine(st);
    await eng.loadInfo();
    _say('warm: ${await Edge.warm(delegate: st.settings.edgeDelegate)}');
    for (final f in files) {
      final name = f.uri.pathSegments.last.replaceAll(RegExp(r'\.[^.]+$'), '');
      // ---------------------------------------------------------------- upload
      if (modes.contains('upload')) {
        if (eng.lastFile != null) eng.lastFile = null;
        final sw = Stopwatch()..start();
        TranslateResult? r;
        try {
          await for (final m in eng.translateFile(f.path, serverRead: widget.job['serverRead'] != false)) {
            if (m is TranslateResult) r = m;
          }
        } catch (e) {
          _say('$name upload failed: $e');
        }
        final ex = eng.lastFile;
        if (ex != null) {
          final t0 = ex.frames.isEmpty ? 0.0 : ex.frames.first.t;
          await _write('${out.path}/${name}_$tag.json', jsonEncode({
            'name': name, 'width': ex.width, 'height': ex.height, 'extract_ms': ex.ms, 'mp_ms': ex.mpMs, 'delegate': ex.delegate,
            'frames': [for (final x in ex.frames) x.toJson(t0)],
            'crops': [for (final c in ex.crops) c.toJson(t0)],
          }));
        }
        final row = eng.timings.isNotEmpty ? Map<String, Object?>.from(eng.timings.last) : <String, Object?>{};
        rows.add({...row, 'name': name, 'mode': 'upload', 'wall_ms': sw.elapsedMilliseconds, 'ok': r != null});
        _say('$name upload ${sw.elapsedMilliseconds} ms (extract ${ex?.ms.round()} ms, ${ex?.frames.length} frames) → ${r?.signs.map((x) => x.word).join(' ')}');
      }
      // ---------------------------------------------------------------- start–stop and live through the camera path
      for (final mode in [if (modes.contains('manual')) EngineMode.manual, if (modes.contains('live')) EngineMode.live]) {
        final n0 = eng.timings.length;
        final ended = Completer<void>();
        eng.replayEnded = () {
          if (!ended.isCompleted) ended.complete();
        };
        eng.mode = mode;
        final ok = await eng.open(replay: f.path, replaySlow: (widget.job['slow'] as num?)?.toDouble() ?? 1, replayServerColors: widget.job['serverColors'] == true);
        if (!ok) {
          _say('$name $mode: open failed ${eng.error}');
          continue;
        }
        if (mode == EngineMode.manual) {
          // Start at the first analysed frame
          while (eng.fps == 0 && !ended.isCompleted) {
            await Future<void>.delayed(const Duration(milliseconds: 20));
          }
          eng.startRec();
        }
        await ended.future.timeout(const Duration(seconds: 90), onTimeout: () {});
        if (mode == EngineMode.manual) {
          await eng.stopRec();
        } else {
          // the clip ended: wait for the end-of-sentence wait + the request + speech
          final until = DateTime.now().add(const Duration(seconds: 12));
          while (DateTime.now().isBefore(until) && (eng.liveState != LiveState.waiting || eng.progress != null || eng.speaking.isNotEmpty)) {
            await Future<void>.delayed(const Duration(milliseconds: 50));
          }
        }
        while (eng.speaking.isNotEmpty) {
          await Future<void>.delayed(const Duration(milliseconds: 50));
        }
        await eng.close();
        final got = eng.timings.sublist(n0);
        for (final g in got) {
          rows.add({...g, 'name': name, 'mode': mode.name, 'fps': eng.fps, 'frame_ms': eng.frameMs, 'delegate': eng.delegate});
        }
        _say('$name ${mode.name}: ${got.length} result(s) ${got.map((g) => g['words']).join(' | ')}');
        await Future<void>.delayed(const Duration(milliseconds: 600));
      }
      await _write('${out.path}/summary_$tag.json', const JsonEncoder.withIndent(' ').convert(rows));
    }
    await _write('${out.path}/done_$tag', 'ok');
    _say('done');
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Benchmark')),
        body: ListView(padding: const EdgeInsets.all(12), children: [for (final l in _log) Text(l, style: const TextStyle(fontSize: 12))]),
      );
}
