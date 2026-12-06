import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'core/settings.dart';
import 'core/theme.dart';
import 'ui/bench_page.dart';
import 'ui/shell.dart';
import 'ui/sign_camera_page.dart';
import 'ui/widgets.dart';

/// ThaiSLM Mobile — hybrid edge–cloud client of the ThaiSLM server (docker-compose.yml): on Android the phone runs MediaPipe and sends
/// landmarks only; the server reads the signs, writes the sentence and speaks it (web build / iOS: the clip is uploaded, the server extracts).
///
/// Developer switches: the benchmark runner (ui/bench_page.dart) opens when the app's private folder holds `bench/run.json` (only adb can
/// put it there; scripts/latency_opt/mobile_bench.py does); `--dart-define=THAISLM_REPLAY=<path on the device>` opens the camera screen
/// with that video played through the camera path (demos / tests without a person in front of the camera).
const _replay = String.fromEnvironment('THAISLM_REPLAY');
Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  SystemChrome.setSystemUIOverlayStyle(SystemUiOverlayStyle.dark.copyWith(statusBarColor: Colors.transparent));
  final state = await AppState.load();
  final bench = await BenchPage.request();
  runApp(ThaiSlmApp(state: state, bench: bench));
}

class ThaiSlmApp extends StatelessWidget {
  const ThaiSlmApp({super.key, required this.state, this.bench});
  final AppState state;
  final Map<String, dynamic>? bench;

  @override
  Widget build(BuildContext context) => AppScope(
        state: state,
        child: MaterialApp(
          title: 'ThaiSLM',
          debugShowCheckedModeBanner: false,
          theme: buildTheme(),
          home: bench != null ? BenchPage(job: bench!) : _replay.isNotEmpty ? const SignCameraPage(replay: _replay) : const Shell(),
        ),
      );
}
