package com.thaislm.thaislm_mobile.edge

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.PluginRegistry
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.min

/**
 * Hybrid edge–cloud bridge (Flutter ⇄ Android). The phone does the camera and MediaPipe; the server keeps every model that decides a word.
 *
 * MethodChannel "thaislm/edge":
 *   open {lens: front|back, delegate: auto|gpu|cpu, fill, maxFps, faceScale, faceShift, replay?: path} → {texture, width, height, delegate}
 *        starts the camera (CameraX ImageAnalysis, RGBA, upright, latest frame only) — or, with `replay`, a video file played in real time
 *        through the SAME analysis path (tests / demos without a person in front of the camera).
 *   close · face {on} (cut face crops for the face branch) · extractFile {path, faceScale, faceShift} → {width, height, frames, crops, ms}
 *        (upload mode: the server's own sampling — frames at ≤ 25 fps on their timestamps, longest side ≤ 1280, a face crop every 0.2 s)
 *   cancel (stops a running extractFile)
 * EventChannel "thaislm/edge/frames": {type: frame, f: double[454], crop?: {...}, ms, fill, fps} per analysed frame (one small binary
 *   message: the landmark buffer stays the app's single copy in Dart), {type: progress, p}, {type: error, message}.
 * The preview is a Flutter texture: the analysed frame itself with its landmarks drawn on it (exactly what MediaPipe saw, always aligned).
 */
class EdgePlugin : FlutterPlugin, ActivityAware, PluginRegistry.RequestPermissionsResultListener, MethodChannel.MethodCallHandler,
    EventChannel.StreamHandler {
    private lateinit var ctx: Context
    private lateinit var textures: TextureRegistry
    private var methods: MethodChannel? = null
    private var events: EventChannel? = null
    private var sink: EventChannel.EventSink? = null
    private val main = Handler(Looper.getMainLooper())

    private val worker: ExecutorService = Executors.newSingleThreadExecutor { r -> Thread(r, "thaislm-edge").apply { priority = Thread.MAX_PRIORITY } }
    private var extractor: Extractor? = null
    private var extractorKey = ""
    private var provider: ProcessCameraProvider? = null
    private var owner: CamOwner? = null
    private var producer: TextureRegistry.SurfaceProducer? = null
    private val gen = AtomicInteger(0)
    private val cancelFile = AtomicBoolean(false)
    @Volatile private var faceOn = true
    @Volatile private var faceScale = 1.22
    @Volatile private var faceShift = 0.16
    @Volatile private var minGapMs = 0.0
    private var faceN = 0
    private var lastCrop = -1e12
    private var lastT = -1e12
    private var t0Ns = 0L
    private val fpsWin = ArrayDeque<Long>()
    private var buf: Bitmap? = null

    override fun onAttachedToEngine(b: FlutterPlugin.FlutterPluginBinding) {
        ctx = b.applicationContext
        textures = b.textureRegistry
        methods = MethodChannel(b.binaryMessenger, "thaislm/edge").also { it.setMethodCallHandler(this) }
        events = EventChannel(b.binaryMessenger, "thaislm/edge/frames").also { it.setStreamHandler(this) }
    }

    // ------------------------------------------------------------------------------------------------------------------- camera permission
    // CameraX does not ask for the CAMERA permission itself: the first open asks the user (the old cloud screen's camera plugin used to)
    private var activity: Activity? = null
    private var actBinding: ActivityPluginBinding? = null
    private var permWaiting: ((Boolean) -> Unit)? = null
    private val PERM_REQ = 4711

    override fun onAttachedToActivity(b: ActivityPluginBinding) { activity = b.activity; actBinding = b; b.addRequestPermissionsResultListener(this) }
    override fun onDetachedFromActivityForConfigChanges() = onDetachedFromActivity()
    override fun onReattachedToActivityForConfigChanges(b: ActivityPluginBinding) = onAttachedToActivity(b)
    override fun onDetachedFromActivity() { actBinding?.removeRequestPermissionsResultListener(this); actBinding = null; activity = null }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, grants: IntArray): Boolean {
        if (code != PERM_REQ) return false
        val cb = permWaiting; permWaiting = null
        cb?.invoke(grants.isNotEmpty() && grants[0] == PackageManager.PERMISSION_GRANTED)
        return true
    }

    private fun withCamera(then: (Boolean) -> Unit) {
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) return then(true)
        val a = activity ?: return then(false)
        permWaiting?.invoke(false)
        permWaiting = then
        androidx.core.app.ActivityCompat.requestPermissions(a, arrayOf(Manifest.permission.CAMERA), PERM_REQ)
    }

    override fun onDetachedFromEngine(b: FlutterPlugin.FlutterPluginBinding) {
        stopCamera()
        worker.execute { extractor?.close(); extractor = null }
        worker.shutdown()
        methods?.setMethodCallHandler(null); events?.setStreamHandler(null)
    }

    override fun onListen(arguments: Any?, s: EventChannel.EventSink?) { sink = s }
    override fun onCancel(arguments: Any?) { sink = null }

    private fun emit(m: Map<String, Any?>) = main.post { sink?.success(m) }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "open" -> open(call, result)
            "close" -> { stopCamera(); result.success(null) }
            "face" -> { faceOn = call.argument<Boolean>("on") ?: true; result.success(null) }
            "extractFile" -> extractFile(call, result)
            "cancel" -> { cancelFile.set(true); result.success(null) }
            "warm" -> worker.execute {
                try { ensureExtractor(call.argument<String>("delegate") ?: "auto", call.argument<Boolean>("fill") ?: true); main.post { result.success(extractor?.delegate) } }
                catch (e: Throwable) { main.post { result.error("extractor", e.message, null) } }
            }
            else -> result.notImplemented()
        }
    }

    /** One extractor for the app (model load ~0.5–2 s), rebuilt only when its settings change. Runs on the worker thread. */
    private fun ensureExtractor(delegate: String, fill: Boolean): Extractor {
        val key = "$delegate|$fill"
        val e = extractor
        // reuse when it already is what is asked: same set-up, or "auto" / a request the loaded one satisfies (an auto load that ended on the
        // CPU serves a later "cpu" request — the app asks "cpu" once it knows the GPU fails here)
        val fits = e != null && extractorKey.endsWith("|$fill") &&
            (key == extractorKey || delegate == "auto" || delegate.uppercase() == e.delegate || (delegate == "gpu" && e.delegate.startsWith("GPU")))
        if (e != null && fits) { e.reset(); return e }
        e?.close()
        return Extractor(ctx, delegate, fill).also { extractor = it; extractorKey = key }
    }

    // ------------------------------------------------------------------------------------------------------------------- camera / replay
    private fun open(call: MethodCall, result: MethodChannel.Result) {
        stopCamera()
        val g = gen.incrementAndGet()
        faceScale = call.argument<Double>("faceScale") ?: 1.22
        faceShift = call.argument<Double>("faceShift") ?: 0.16
        val maxFps = call.argument<Int>("maxFps") ?: 0
        minGapMs = if (maxFps > 0) 1000.0 / maxFps - 2 else 0.0
        faceOn = call.argument<Boolean>("face") ?: true
        val delegate = call.argument<String>("delegate") ?: "auto"
        val fill = call.argument<Boolean>("fill") ?: true
        val replay = call.argument<String>("replay")
        val slow = (call.argument<Double>("replaySlow") ?: 1.0).coerceIn(1.0, 10.0)
        val replayColors = call.argument<Boolean>("replayServerColors") ?: false
        val front = (call.argument<String>("lens") ?: "front") == "front"
        val p = textures.createSurfaceProducer()
        producer = p
        faceN = 0; lastCrop = -1e12; lastT = -1e12; fpsWin.clear()
        worker.execute {
            val ex = try { ensureExtractor(delegate, fill) } catch (e: Throwable) {
                main.post { result.error("extractor", "MediaPipe could not start: ${e.message}", null) }; return@execute
            }
            if (replay != null) {
                main.post { result.success(mapOf("texture" to p.id(), "delegate" to ex.delegate, "replay" to true)) }
                worker.execute { replayFile(replay, g, slow, replayColors) }
            } else main.post {
                withCamera { ok ->
                    if (ok) startCamera(front, g, ex.delegate, result)
                    else result.error("denied", "camera permission denied", null)
                }
            }
        }
    }

    private fun startCamera(front: Boolean, g: Int, delegate: String, result: MethodChannel.Result) {
        val fut = ProcessCameraProvider.getInstance(ctx)
        fut.addListener({
            if (g != gen.get()) { result.error("closed", "closed", null); return@addListener }
            try {
                val prov = fut.get(); provider = prov
                val own = CamOwner(); owner = own
                // 4:3 = the whole sensor (the web opens the widest view too), 720 lines: what the web sends; more pixels only cost time
                val sel = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                    .setResolutionStrategy(ResolutionStrategy(Size(960, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                    .build()
                val ana = ImageAnalysis.Builder()
                    .setResolutionSelector(sel)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)     // a slow phone runs at a lower rate, never a queue
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setOutputImageRotationEnabled(true)                                   // upright frames (the app is portrait)
                    .setTargetRotation(Surface.ROTATION_0)
                    .build()
                t0Ns = 0L
                ana.setAnalyzer(worker) { img -> analyze(img, g) }
                val cs = if (front && prov.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)) CameraSelector.DEFAULT_FRONT_CAMERA
                         else if (prov.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                prov.unbindAll()
                prov.bindToLifecycle(own, cs, ana)
                own.start()
                val res = ana.resolutionInfo?.resolution
                result.success(mapOf("texture" to producer?.id(), "delegate" to delegate, "front" to (cs == CameraSelector.DEFAULT_FRONT_CAMERA),
                    "width" to (res?.width ?: 0), "height" to (res?.height ?: 0)))
            } catch (e: Throwable) {
                Log.e(Extractor.TAG, "camera failed", e)
                result.error("camera", e.message, null)
            }
        }, ContextCompat.getMainExecutor(ctx))
    }

    private fun stopCamera() {
        gen.incrementAndGet()
        try { provider?.unbindAll() } catch (_: Throwable) {}
        owner?.stop(); owner = null
        val p = producer; producer = null
        if (p != null) worker.execute { try { p.release() } catch (_: Throwable) {} }
    }

    private fun analyze(img: ImageProxy, g: Int) {
        try {
            if (g != gen.get()) return
            val tNs = img.imageInfo.timestamp
            if (t0Ns == 0L) t0Ns = tNs
            val tMs = (tNs - t0Ns) / 1e6 + 1000.0                       // camera clock (monotonic), ms
            if (tMs - lastT < minGapMs) return                          // optional frame-rate cap (experiments; 0 = none, as the web)
            val w = img.width; val h = img.height
            if (t0Ns == tNs) Log.i(Extractor.TAG, "camera frames ${w}x$h, rotation ${img.imageInfo.rotationDegrees}")   // first frame of a session
            var b = buf
            if (b == null || b.width != w || b.height != h) { b?.recycle(); b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888); buf = b }
            val plane = img.planes[0]
            val bb = plane.buffer.apply { rewind() }
            if (plane.rowStride == w * 4) b!!.copyPixelsFromBuffer(bb)
            else {                                                        // padded rows: copy row by row
                val row = ByteArray(w * 4); val out = java.nio.ByteBuffer.allocate(w * h * 4)
                for (y in 0 until h) { bb.position(y * plane.rowStride); bb.get(row); out.put(row) }
                out.rewind(); b!!.copyPixelsFromBuffer(out)
            }
            process(b!!, tMs, g, crops = true)
        } catch (e: Throwable) {
            Log.w(Extractor.TAG, "frame failed: ${e.message}")
        } finally { img.close() }
    }

    /** The shared per-frame path (camera and replay): MediaPipe → face crop (web cadence) → preview → one event to Dart. */
    private fun process(b: Bitmap, tMs: Double, g: Int, crops: Boolean) {
        val ex = extractor ?: return
        val t0 = SystemClock.elapsedRealtimeNanos()
        val f = ex.detect(b, tMs) ?: return
        lastT = tMs
        var crop: Map<String, Any?>? = null
        if (crops && faceOn && f.nFace == 68) {
            // web loop: the expression model is fed every 3rd frame that has a face, and cuts a crop at most every 180 ms
            if (faceN++ % 3 == 0 && tMs - lastCrop >= 180) {
                FaceCropper.crop(b, f, faceScale, faceShift)?.let { c -> lastCrop = tMs; crop = cropMap(c, tMs) }
            }
        }
        val ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
        val now = SystemClock.elapsedRealtime()
        fpsWin.addLast(now); while (fpsWin.isNotEmpty() && now - fpsWin.first() > 1000) fpsWin.removeFirst()
        draw(b, f, g)
        emit(mapOf("type" to "frame", "f" to f.toArray(), "crop" to crop, "ms" to ms, "hol" to ex.holisticMs, "fill" to ex.fillMs,
            "fps" to fpsWin.size, "w" to b.width, "h" to b.height, "delegate" to ex.delegate))
    }

    private fun cropMap(c: FaceCropper.Crop, tMs: Double) = mapOf("t" to tMs, "g" to c.g, "g96" to c.g96, "side" to c.side, "occ" to c.occ, "pts" to c.pts)

    // ------------------------------------------------------------------------------------------------------------------- preview
    /** The preview texture shows the analysed picture itself; the landmarks, face box and expression are drawn by Flutter on top
     *  (ui/landmark_overlay.dart — the website's drawV2 look, the same on Android and in the browser build). */
    private fun draw(b: Bitmap, @Suppress("UNUSED_PARAMETER") f: Extractor.Frame, g: Int) {
        val p = producer ?: return
        if (g != gen.get()) return
        try {
            if (p.width != b.width || p.height != b.height) p.setSize(b.width, b.height)
            val s = p.surface ?: return
            if (!s.isValid) return
            val c: Canvas = s.lockHardwareCanvas()
            try { c.drawBitmap(b, 0f, 0f, null) } finally { s.unlockCanvasAndPost(c) }
        } catch (e: Throwable) { Log.w(Extractor.TAG, "preview: ${e.message}") }
    }

    // ------------------------------------------------------------------------------------------------------------------- video files
    private class Video(val r: MediaMetadataRetriever, val n: Int, val fps: Double, val rot: Int)

    private fun openVideo(path: String): Video {
        val r = MediaMetadataRetriever()
        r.setDataSource(path)
        val n = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toIntOrNull() ?: 0
        val dur = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toDoubleOrNull() ?: 0.0
        var fps = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)?.toDoubleOrNull() ?: 0.0
        if (!(fps > 1 && fps <= 240)) fps = if (n > 1 && dur > 0) n * 1000.0 / dur else 25.0
        if (!(fps > 1 && fps <= 240)) fps = 25.0
        val rot = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
        return Video(r, n, fps, rot)
    }

    /** The frames the server's extract() would read: t = i / fps, kept when t ≥ next_t, next_t = t + 1/25 − 0.25/fps. */
    private fun sampled(v: Video): List<Int> {
        val out = ArrayList<Int>(); var next = 0.0
        for (i in 0 until v.n) { val t = i / v.fps; if (t + 1e-6 < next) continue; next = t + 1.0 / 25 - 0.25 / v.fps; out.add(i) }
        return out
    }

    /** Upright, longest side ≤ 1280 by area averaging (server extract: cv2.INTER_AREA), ARGB_8888. */
    private fun upright(src: Bitmap, v: Video, serverColors: Boolean = false): Bitmap {
        var b = src
        val vw = v.r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: b.width
        val vh = v.r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: b.height
        val wantPortrait = if (v.rot == 90 || v.rot == 270) vw > vh else vh > vw
        if (v.rot != 0 && (b.height > b.width) != wantPortrait && b.width != b.height) {     // the retriever did not apply the rotation
            val m = Matrix().apply { postRotate(v.rot.toFloat()) }
            b = Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true).also { if (it !== src) src.recycle() }
        }
        if (b.config != Bitmap.Config.ARGB_8888) { val o = b; b = o.copy(Bitmap.Config.ARGB_8888, false); o.recycle() }
        val s = 1280.0 / max(b.width, b.height)
        val to601 = serverColors && vw.toLong() * vh >= 1280L * 720
        if (s < 1 || to601) {                              // the server's reading: INTER_AREA to ≤ 1280 px, BT.601 colours (AreaResize)
            val o = b
            b = AreaResize.prepare(o, if (s < 1) Math.round(o.width * s).toInt() else o.width, if (s < 1) Math.round(o.height * s).toInt() else o.height, to601)
            o.recycle()
        }
        return b
    }

    private fun frames(v: Video, idx: List<Int>, serverColors: Boolean = false, each: (Int, Bitmap) -> Boolean) {
        val p = MediaMetadataRetriever.BitmapParams().apply { preferredConfig = Bitmap.Config.ARGB_8888 }
        var k = 0
        while (k < idx.size) {
            // consecutive runs decoded together (sequential decode, no seek per frame); 4 at a time bounds the memory (4 × 1080p ≈ 33 MB)
            val a = idx[k]; var e = k
            while (e + 1 < idx.size && idx[e + 1] - a < 4 && e - k < 3) e++
            val count = idx[e] - a + 1
            val list = try { v.r.getFramesAtIndex(a, count, p) } catch (x: Throwable) { Log.w(Extractor.TAG, "decode $a+$count: ${x.message}"); emptyList() }
            val want = idx.subList(k, e + 1).toHashSet()
            var stop = false
            list.forEachIndexed { j, bm ->
                if (!stop && want.contains(a + j)) { if (!each(a + j, upright(bm, v, serverColors))) stop = true } else bm.recycle()
            }
            if (stop) return
            k = e + 1
        }
    }

    private fun extractFile(call: MethodCall, result: MethodChannel.Result) {
        val path = call.argument<String>("path") ?: return result.error("args", "no path", null)
        val scale = call.argument<Double>("faceScale") ?: 1.22
        val shift = call.argument<Double>("faceShift") ?: 0.16
        val delegate = call.argument<String>("delegate") ?: "auto"
        val fill = call.argument<Boolean>("fill") ?: true
        val serverRead = call.argument<Boolean>("serverRead") ?: true      // upload = the server's video reading (recovery on, fill without pause)
        cancelFile.set(false)
        worker.execute {
            val t0 = SystemClock.elapsedRealtime()
            try {
                val ex = ensureExtractor(delegate, fill)
                ex.reset()
                val v = openVideo(path)
                val idx = sampled(v)
                val out = ArrayList<DoubleArray>(idx.size)
                val crops = ArrayList<Map<String, Any?>>()
                var W = 0; var H = 0; var last = -1e9; var holMs = 0.0
                // decoding runs on its own thread, MediaPipe on this one (a bounded queue of 3 frames: memory stays flat, both cores busy)
                val q = java.util.concurrent.ArrayBlockingQueue<Pair<Int, Bitmap?>>(3)
                var decodeErr: Throwable? = null
                val dec = Thread({
                    try { frames(v, idx, serverColors = serverRead) { i, b -> if (cancelFile.get()) { b.recycle(); false } else { q.put(i to b); true } } }
                    catch (e: Throwable) { decodeErr = e }
                    finally { q.put(-1 to null) }
                }, "thaislm-decode").apply { start() }
                var decMs = 0.0
                while (true) {
                    val tw = System.nanoTime()
                    val (i, b0) = q.take()
                    decMs += (System.nanoTime() - tw) / 1e6
                    val b = b0 ?: break
                    if (cancelFile.get()) { b.recycle(); continue }
                    val t = i / v.fps * 1000.0
                    W = b.width; H = b.height
                    val f = ex.detect(b, t, server = serverRead)
                    holMs += ex.holisticMs + ex.fillMs
                    if (f != null) {
                        out.add(f.toArray().copyOf())
                        if (f.nFace == 68 && t / 1000 - last >= 0.2 - 1e-6) {          // face_fer.crops_from_video: one every 0.2 s where there is a face
                            FaceCropper.crop(b, f, scale, shift)?.let { c -> crops.add(cropMap(c, t)); last = t / 1000 }
                        }
                    }
                    b.recycle()
                    if (out.size % 10 == 0) emit(mapOf("type" to "progress", "p" to out.size.toDouble() / max(1, idx.size)))
                }
                dec.join()
                decodeErr?.let { throw it }
                v.r.release()
                Log.i(Extractor.TAG, "extractFile ${File(path).name}: ${out.size}/${idx.size} frames, empty ${ex.emptyN}, mediapipe ${holMs.toInt()} ms, waiting for the decoder ${decMs.toInt()} ms, fps ${v.fps}, rot ${v.rot}, ${W}x$H")
                ex.emptyN = 0
                if (cancelFile.get()) { main.post { result.error("cancelled", "cancelled", null) }; return@execute }
                val ms = SystemClock.elapsedRealtime() - t0
                main.post { result.success(mapOf("width" to W, "height" to H, "frames" to out, "crops" to crops, "ms" to ms, "mp_ms" to holMs,
                    "fps" to v.fps, "delegate" to ex.delegate)) }
            } catch (e: Throwable) {
                Log.e(Extractor.TAG, "extractFile failed", e)
                main.post { result.error("extract", e.message, null) }
            }
        }
    }

    /** Replay: a video file through the camera path, like a camera: a decoder thread delivers the frames in real time into a one-frame slot
     *  (the newest replaces an unread one, = CameraX STRATEGY_KEEP_ONLY_LATEST), this thread analyses whatever is newest when it is free. */
    /** [slow] > 1: a time-dilated replay for tests on a slow emulator — the frames keep their video timestamps, the wall clock is slowed. */
    private fun replayFile(path: String, g: Int, slow: Double = 1.0, serverColors: Boolean = false) {
        try {
            val v = openVideo(path)
            val slot = java.util.concurrent.atomic.AtomicReference<Pair<Double, Bitmap>?>(null)
            val done = AtomicBoolean(false)
            val dec = Thread({
                try {
                    val start = SystemClock.elapsedRealtime()
                    frames(v, (0 until v.n).toList(), serverColors) { i, b ->
                        if (g != gen.get()) { b.recycle(); return@frames false }
                        val t = i / v.fps * 1000.0
                        val now = (SystemClock.elapsedRealtime() - start).toDouble()
                        if (t * slow > now) Thread.sleep(min(1000L, (t * slow - now).toLong()))
                        slot.getAndSet(t to b)?.second?.recycle()                       // an unread older frame is dropped
                        true
                    }
                } catch (e: Throwable) { Log.w(Extractor.TAG, "replay decode: ${e.message}") } finally { done.set(true) }
            }, "thaislm-replay").apply { start() }
            var shown = 0
            while (g == gen.get()) {
                val x = slot.getAndSet(null)
                if (x == null) { if (done.get()) break; Thread.sleep(2); continue }
                if (x.first + 1000.0 - lastT >= minGapMs) { process(x.second, x.first + 1000.0, g, crops = true); shown++ }
                x.second.recycle()
            }
            dec.join(2000)
            slot.getAndSet(null)?.second?.recycle()
            // a camera keeps sending frames after the clip's last one: 3 s of an empty view at 10 fps (the person has lowered the hands / left),
            // which is what ends a live sentence
            val w = v.r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 640
            val h = v.r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 360
            val blank = Bitmap.createBitmap(min(w, 1280), min(h, 1280), Bitmap.Config.ARGB_8888).apply { eraseColor(Color.DKGRAY) }
            val t0 = lastT
            for (k in 1..30) {
                if (g != gen.get()) break
                Thread.sleep((100 * slow).toLong())
                process(blank, t0 + 100.0 * k, g, crops = false)
            }
            blank.recycle()
            v.r.release()
            Log.i(Extractor.TAG, "replay ${path.substringAfterLast('/')}: ${v.n} frames, analysed $shown")
            emit(mapOf("type" to "replayEnd", "last" to shown))
        } catch (e: Throwable) {
            Log.e(Extractor.TAG, "replay failed", e)
            emit(mapOf("type" to "error", "message" to "replay: ${e.message}"))
        }
    }

    /** CameraX needs a lifecycle; the camera runs only between open and close (not with the activity). */
    private class CamOwner : LifecycleOwner {
        private val reg = LifecycleRegistry(this)
        override val lifecycle: Lifecycle get() = reg
        init { reg.currentState = Lifecycle.State.CREATED }
        fun start() { reg.currentState = Lifecycle.State.RESUMED }
        fun stop() { try { reg.currentState = Lifecycle.State.DESTROYED } catch (_: Throwable) {} }
    }
}
