import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'core/settings.dart';
import 'core/theme.dart';
import 'ui/shell.dart';
import 'ui/widgets.dart';

/// ThaiSLM Mobile — a cloud-based client of the ThaiSLM server (docker-compose.yml): the phone records and shows,
/// the server reads the signs, writes the sentence and speaks it.
Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  SystemChrome.setSystemUIOverlayStyle(SystemUiOverlayStyle.dark.copyWith(statusBarColor: Colors.transparent));
  final state = await AppState.load();
  runApp(ThaiSlmApp(state: state));
}

class ThaiSlmApp extends StatelessWidget {
  const ThaiSlmApp({super.key, required this.state});
  final AppState state;

  @override
  Widget build(BuildContext context) => AppScope(
        state: state,
        child: MaterialApp(
          title: 'ThaiSLM',
          debugShowCheckedModeBanner: false,
          theme: buildTheme(),
          home: const Shell(),
        ),
      );
}
