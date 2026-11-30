import 'package:cupertino_ui/cupertino_ui.dart' show CupertinoPageTransitionsBuilder;
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

/// ThaiSLM palette (webapp/web/app/globals.css, Figma "ThaiSLM v2"): teal = the sign side, deep teal = text / speech side.
/// Headings: Prompt · body: IBM Plex Sans Thai.
class C {
  static const ink = Color(0xFF14302F);
  static const ink2 = Color(0xFF4B6362);
  static const ink3 = Color(0xFF6B8180);
  static const ink4 = Color(0xFF93A5A4);
  static const sand = Color(0xFFF3F9F9);
  static const teal50 = Color(0xFFF3F9F9);
  static const teal100 = Color(0xFFE3F0F0);
  static const teal200 = Color(0xFFCFE6E6);
  static const teal300 = Color(0xFF66B2B2);
  static const teal600 = Color(0xFF008081);
  static const teal700 = Color(0xFF006D6D);
  static const teal800 = Color(0xFF004C4C);
  static const night = Color(0xFF003C3C);
  static const stage = Color(0xFF0A5C5C);
  static const rec = Color(0xFFE11D48);
  static const amber100 = Color(0xFFFEF3C7);
  static const amber300 = Color(0xFFFCD34D);
  static const amber700 = Color(0xFFB45309);
  static const ok = Color(0xFF16A34A);

  static const heroGradient = LinearGradient(begin: Alignment.topLeft, end: Alignment.bottomRight, colors: [Color(0xFF00898A), teal800]);
  static const deepGradient = LinearGradient(begin: Alignment.topLeft, end: Alignment.bottomRight, colors: [teal800, night]);

  static List<BoxShadow> shadow([double k = 1]) => [
        BoxShadow(color: teal800.withValues(alpha: 0.16 * k), blurRadius: 24 * k, offset: Offset(0, 10 * k)),
      ];
}

/// Motion: one set of curves and durations for the whole app.
class M {
  static const fast = Duration(milliseconds: 180);
  static const med = Duration(milliseconds: 320);
  static const slow = Duration(milliseconds: 560);
  static const out = Cubic(.22, 1, .36, 1);
  static const spring = Cubic(.34, 1.56, .64, 1);
}

TextStyle head(double size, {FontWeight w = FontWeight.w700, Color c = C.ink, double? h}) =>
    GoogleFonts.prompt(fontSize: size, fontWeight: w, color: c, height: h);

ThemeData buildTheme() {
  final base = ThemeData(
    useMaterial3: true,
    colorScheme: ColorScheme.fromSeed(seedColor: C.teal600, primary: C.teal600, secondary: C.teal800, surface: Colors.white, brightness: Brightness.light),
    scaffoldBackgroundColor: C.sand,
    splashFactory: InkSparkle.splashFactory,
  );
  final body = GoogleFonts.ibmPlexSansThaiTextTheme(base.textTheme).apply(bodyColor: C.ink, displayColor: C.ink);
  return base.copyWith(
    textTheme: body.copyWith(
      headlineLarge: head(30),
      headlineMedium: head(24),
      headlineSmall: head(20),
      titleLarge: head(18, w: FontWeight.w600),
    ),
    appBarTheme: AppBarTheme(
      backgroundColor: Colors.transparent,
      elevation: 0,
      scrolledUnderElevation: 0,
      foregroundColor: C.ink,
      centerTitle: false,
      titleTextStyle: head(20),
      systemOverlayStyle: SystemUiOverlayStyle.dark.copyWith(statusBarColor: Colors.transparent),
    ),
    pageTransitionsTheme: const PageTransitionsTheme(builders: {
      TargetPlatform.android: FadeForwardsPageTransitionsBuilder(),
      TargetPlatform.iOS: CupertinoPageTransitionsBuilder(),
    }),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        backgroundColor: C.teal800,
        foregroundColor: Colors.white,
        minimumSize: const Size(0, 52),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
        textStyle: GoogleFonts.ibmPlexSansThai(fontSize: 16, fontWeight: FontWeight.w600),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        foregroundColor: C.teal700,
        minimumSize: const Size(0, 52),
        side: const BorderSide(color: C.teal200, width: 2),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
        textStyle: GoogleFonts.ibmPlexSansThai(fontSize: 16, fontWeight: FontWeight.w600),
      ),
    ),
    segmentedButtonTheme: SegmentedButtonThemeData(
      style: ButtonStyle(
        backgroundColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? C.teal800 : Colors.white),
        foregroundColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? Colors.white : C.ink2),
        side: const WidgetStatePropertyAll(BorderSide(color: C.teal200)),
        textStyle: WidgetStatePropertyAll(GoogleFonts.ibmPlexSansThai(fontSize: 14, fontWeight: FontWeight.w600)),
      ),
    ),
    switchTheme: SwitchThemeData(
      thumbColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? Colors.white : C.ink4),
      trackColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? C.teal600 : C.teal100),
      trackOutlineColor: const WidgetStatePropertyAll(Colors.transparent),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: Colors.white,
      contentPadding: const EdgeInsets.symmetric(horizontal: 18, vertical: 16),
      border: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: const BorderSide(color: C.teal200, width: 1.5)),
      enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: const BorderSide(color: C.teal200, width: 1.5)),
      focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: const BorderSide(color: C.teal600, width: 2)),
      hintStyle: GoogleFonts.ibmPlexSansThai(color: C.ink4),
    ),
    snackBarTheme: SnackBarThemeData(
      behavior: SnackBarBehavior.floating,
      backgroundColor: C.night,
      contentTextStyle: GoogleFonts.ibmPlexSansThai(color: Colors.white, fontSize: 15),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
    ),
    bottomSheetTheme: const BottomSheetThemeData(
      backgroundColor: Colors.white,
      showDragHandle: true,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(28))),
    ),
    dividerTheme: const DividerThemeData(color: C.teal100, thickness: 1),
  );
}
