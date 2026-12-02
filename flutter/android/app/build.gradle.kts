plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.thaislm.thaislm_mobile"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // TODO: Specify your own unique Application ID (https://developer.android.com/studio/build/application-id.html).
        applicationId = "com.thaislm.thaislm_mobile"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        minSdk = maxOf(flutter.minSdkVersion, 28)      // 28: MediaMetadataRetriever.getFramesAtIndex (upload mode decodes on the phone)
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    // Mobile v2 (edge extraction): the web's own MediaPipe models are the app's assets — one copy in the repository, the same files the
    // browser loads (webapp/web/public/models), so the phone and the web extract with identical networks. Stored uncompressed (MediaPipe maps them).
    sourceSets["main"].assets.srcDir("../../../webapp/web/public/models")
    androidResources { noCompress += "task" }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
            // R8 breaks MediaPipe Tasks at run time (protobuf fields read by reflection, Flogger's stack-based caller lookup): no code
            // shrinking — the APK is mostly MediaPipe's native libraries and the two models anyway
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}

dependencies {
    // MediaPipe Tasks (HolisticLandmarker + HandLandmarker): 1.0.0 = the Android release nearest the web's @mediapipe/tasks-vision 1.0.1 and the
    // server's mediapipe 1.0.1 (same C++ graphs and models)
    // Its Java classes call the FULL protobuf API (Any.Builder.build(): Any) while its POM asks for protobuf-javalite, which fails at run time
    // ("No virtual method build()…Any$Builder"): use protobuf-java of the same version instead (a superset that also holds the lite runtime).
    implementation("com.google.mediapipe:tasks-vision:1.0.0") { exclude(group = "com.google.protobuf", module = "protobuf-javalite") }
    implementation("com.google.protobuf:protobuf-java:4.26.1")
    // CameraX ImageAnalysis: RGBA frames, rotation done by the camera pipeline, latest-frame-only back-pressure
    implementation("androidx.camera:camera-core:1.4.2")
    implementation("androidx.camera:camera-camera2:1.4.2")
    implementation("androidx.camera:camera-lifecycle:1.4.2")
}
