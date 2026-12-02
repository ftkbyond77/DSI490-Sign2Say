import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../core/theme.dart';
import '../core/audio.dart';
import '../core/edge.dart';
import '../core/engine.dart' show beginGpuTrial;
import 'capture_page.dart';
import 'history_page.dart';
import 'home_page.dart';
import 'settings_page.dart';
import 'sign_camera_page.dart';
import 'text_sign_page.dart';
import 'widgets.dart';

/// Three tabs (home · text → sign · history) on a floating bar, with the camera as the big centre action.
class Shell extends StatefulWidget {
  const Shell({super.key});

  static void openCamera(BuildContext context) {
    HapticFeedback.mediumImpact();
    Voice.instance.unlock(); // web build: the tap that opens the camera allows the live mode's speech later (iPhone Safari)
    Navigator.of(context).push(PageRouteBuilder<void>(
      transitionDuration: M.slow,
      reverseTransitionDuration: M.med,
      // Android: on-device MediaPipe (live / start–stop / upload, landmarks only); elsewhere the cloud capture (the clip is uploaded)
      pageBuilder: (_, _, _) => Edge.supported ? const SignCameraPage() : const CapturePage(),
      transitionsBuilder: (_, a, _, c) {
        final curved = CurvedAnimation(parent: a, curve: M.out);
        return FadeTransition(opacity: curved, child: ScaleTransition(scale: Tween(begin: .94, end: 1.0).animate(curved), child: c));
      },
    ));
  }

  @override
  State<Shell> createState() => _ShellState();
}

class _ShellState extends State<Shell> {
  int _tab = 0;

  void go(int i) {
    if (i == _tab) return;
    HapticFeedback.selectionClick();
    setState(() => _tab = i);
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final st = AppScope.read(context);
      st.refreshStatus();
      // the phone's MediaPipe loads in the background now (0.5–2 s on phones), not when the camera button is pressed (the web's preloadDetector)
      if (Edge.supported) {
        beginGpuTrial(st).then((_) => Edge.warm(delegate: st.settings.effectiveDelegate)).then((d) => d == null ? null : st.update((x) => x.noteDelegate(d)));
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final pages = [HomePage(onTab: go), const TextSignPage(), const HistoryPage()];
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.dark.copyWith(statusBarColor: Colors.transparent), // dark icons again after the (dark) camera
      child: _scaffold(pages),
    );
  }

  Widget _scaffold(List<Widget> pages) {
    return Scaffold(
      extendBody: true,
      body: AnimatedSwitcher(
        duration: M.med,
        switchInCurve: M.out,
        transitionBuilder: (c, a) => FadeTransition(
          opacity: a,
          child: SlideTransition(position: Tween(begin: const Offset(0, .025), end: Offset.zero).animate(a), child: c),
        ),
        child: KeyedSubtree(key: ValueKey(_tab), child: pages[_tab]),
      ),
      bottomNavigationBar: _NavBar(tab: _tab, onTab: go),
    );
  }
}

class _NavBar extends StatelessWidget {
  const _NavBar({required this.tab, required this.onTab});
  final int tab;
  final ValueChanged<int> onTab;

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      minimum: const EdgeInsets.only(bottom: 12),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 18),
        child: SizedBox(
          height: 84,
          child: Stack(clipBehavior: Clip.none, alignment: Alignment.bottomCenter, children: [
            Container(
              height: 68,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(26),
                boxShadow: [BoxShadow(color: C.teal800.withValues(alpha: .16), blurRadius: 30, offset: const Offset(0, 12))],
              ),
              child: Row(children: [
                _item(0, Icons.home_rounded, 'หน้าหลัก'),
                _item(1, Icons.translate_rounded, 'ข้อความ'),
                const SizedBox(width: 84),
                _item(2, Icons.history_rounded, 'ประวัติ'),
                _settingsItem(context),
              ]),
            ),
            Positioned(
              top: 0,
              child: Pressable(
                onTap: () => Shell.openCamera(context),
                scale: .9,
                child: Container(
                  width: 70,
                  height: 70,
                  decoration: BoxDecoration(
                    gradient: C.heroGradient,
                    shape: BoxShape.circle,
                    border: Border.all(color: C.sand, width: 5),
                    boxShadow: [BoxShadow(color: C.teal800.withValues(alpha: .35), blurRadius: 18, offset: const Offset(0, 8))],
                  ),
                  child: const Icon(Icons.videocam_rounded, color: Colors.white, size: 30),
                ),
              ),
            ),
          ]),
        ),
      ),
    );
  }

  Widget _item(int i, IconData icon, String label) {
    final on = tab == i;
    return Expanded(
      child: Pressable(
        onTap: () => onTab(i),
        child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
          AnimatedContainer(
            duration: M.med,
            curve: M.out,
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 5),
            decoration: BoxDecoration(color: on ? C.teal100 : Colors.transparent, borderRadius: BorderRadius.circular(999)),
            child: Icon(icon, color: on ? C.teal700 : C.ink4, size: 23),
          ),
          const SizedBox(height: 3),
          Text(label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(fontSize: 11, fontWeight: on ? FontWeight.w700 : FontWeight.w500, color: on ? C.teal800 : C.ink4)),
        ]),
      ),
    );
  }

  Widget _settingsItem(BuildContext context) => Expanded(
        child: Pressable(
          onTap: () => openSettings(context),
          child: const Column(mainAxisAlignment: MainAxisAlignment.center, children: [
            Padding(padding: EdgeInsets.symmetric(horizontal: 14, vertical: 5), child: Icon(Icons.settings_rounded, color: C.ink4, size: 23)),
            SizedBox(height: 3),
            Text('ตั้งค่า', style: TextStyle(fontSize: 11, fontWeight: FontWeight.w500, color: C.ink4)),
          ]),
        ),
      );
}
