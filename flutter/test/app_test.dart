import 'package:flutter_test/flutter_test.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:thaislm_mobile/core/models.dart';
import 'package:thaislm_mobile/core/settings.dart';
import 'package:thaislm_mobile/main.dart';
import 'package:thaislm_mobile/ui/result_view.dart';
import 'package:thaislm_mobile/ui/widgets.dart';

void main() {
  setUp(() {
    GoogleFonts.config.allowRuntimeFetching = false; // tests run offline: system font fallback
    SharedPreferences.setMockInitialValues({});
  });

  testWidgets('app renders home, switches tabs', (tester) async {
    final st = await AppState.load();
    await tester.pumpWidget(ThaiSlmApp(state: st));
    await tester.pump(const Duration(seconds: 1));
    expect(find.text('แปลภาษามือ'), findsWidgets);
    await tester.tap(find.text('ข้อความ'));
    await tester.pump(const Duration(seconds: 1));
    expect(find.text('แปลเป็นท่ามือ'), findsOneWidget);
    await tester.tap(find.text('ประวัติ'));
    await tester.pump(const Duration(seconds: 1));
    expect(find.text('ยังไม่มีประวัติ'), findsOneWidget);
  });

  testWidgets('result view shows sentence, [?] chips and cues', (tester) async {
    final st = await AppState.load();
    final r = TranslateResult.fromJson({
      'sentence': '',
      'duration_s': 3.0,
      'language': {'tentative_sentence_th': 'ฉัน ไป'},
      'segments': [
        {'t0': 0.2, 't1': 0.9, 'status': 'accepted', 'word': 'ฉัน', 'p': 0.93, 'candidates': ['ฉัน']},
        {'t0': 1.0, 't1': 1.6, 'status': 'uncertain', 'word': 'ไป', 'p': 0.55, 'candidates': ['ไป', 'มา']},
      ],
      'face': {'negation': true},
    });
    await tester.pumpWidget(AppScope(state: st, child: MaterialApp(home: Scaffold(body: ResultView(r: r)))));
    await tester.pump(const Duration(seconds: 2));
    expect(find.text('ฉัน ไป'), findsOneWidget); // filter 80 %: the tentative sentence
    expect(find.text('[?]'), findsOneWidget); // ไป (55 %) is below the filter
    expect(find.text('ปฏิเสธ (ส่ายหัว)'), findsOneWidget);
    await tester.tap(find.text('[?]'));
    await tester.pump(const Duration(seconds: 1));
    expect(find.text('คำที่ใกล้เคียง'), findsOneWidget);
  });
}
