import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:url_launcher/url_launcher.dart';
import 'package:webview_flutter/webview_flutter.dart';

import '../core/theme.dart';

/// The 3D signing avatar is the web's (three-vrm, /text?q=… signs the text right away): shown in an in-app web view on phones,
/// in a new browser tab on the web build.
Future<void> openAvatar(BuildContext context, Uri url, String text) async {
  if (kIsWeb) {
    await launchUrl(url, webOnlyWindowName: '_blank');
    return;
  }
  await Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => AvatarPage(url: url, text: text)));
}

class AvatarPage extends StatefulWidget {
  const AvatarPage({super.key, required this.url, required this.text});
  final Uri url;
  final String text;

  @override
  State<AvatarPage> createState() => _AvatarPageState();
}

class _AvatarPageState extends State<AvatarPage> {
  late final WebViewController _web;
  int _progress = 0;
  String? _error;

  @override
  void initState() {
    super.initState();
    _web = WebViewController()
      ..setJavaScriptMode(JavaScriptMode.unrestricted)
      ..setBackgroundColor(C.sand)
      ..setNavigationDelegate(NavigationDelegate(
        onProgress: (p) {
          if (mounted) setState(() => _progress = p);
        },
        onWebResourceError: (e) {
          if (mounted && (e.isForMainFrame ?? true)) setState(() => _error = e.description);
        },
      ))
      ..loadRequest(widget.url);
  }

  void _reload() {
    setState(() => _error = null);
    _web.reload();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(
          title: Text(widget.text, maxLines: 1, overflow: TextOverflow.ellipsis),
          actions: [IconButton(tooltip: 'โหลดใหม่', onPressed: _reload, icon: const Icon(Icons.refresh_rounded))],
          bottom: PreferredSize(
            preferredSize: const Size.fromHeight(3),
            child: AnimatedOpacity(
              duration: M.med,
              opacity: _progress < 100 ? 1 : 0,
              child: LinearProgressIndicator(value: _progress / 100, minHeight: 3, color: C.teal600, backgroundColor: Colors.transparent),
            ),
          ),
        ),
        body: _error != null
            ? Center(
                child: Padding(
                  padding: const EdgeInsets.all(28),
                  child: Text('เปิดหน้าอวาตาร์ไม่ได้\n$_error', textAlign: TextAlign.center, style: const TextStyle(color: C.ink2)),
                ),
              )
            : WebViewWidget(controller: _web),
      );
}
