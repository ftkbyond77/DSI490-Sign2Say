package com.thaislm.thaislm_mobile

import com.thaislm.thaislm_mobile.edge.EdgePlugin
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        flutterEngine.plugins.add(EdgePlugin())       // on-device MediaPipe (camera / replay / video files) — see edge/EdgePlugin.kt
    }
}
