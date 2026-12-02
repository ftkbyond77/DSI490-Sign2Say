package com.thaislm.thaislm_mobile.edge

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToLong

/**
 * On-device landmark extractor = a port of the web's MediaPipe worker (webapp/web/public/workers/holistic.worker.js), so the phone sends the
 * server EXACTLY the landmark format and values the web's camera path sends (POST /v1/translate, WS /v1/live):
 *   * the same models (holistic_landmarker.task, hand_landmarker.task — the web's own files, bundled as assets) and the same options
 *     (VIDEO mode, face blendshapes, pose detection / presence 0.5, hand landmarks 0.5);
 *   * the same packing (`pack`): pose 33 × [x, y, z, visibility], hands 21 × [x, y, z], the 68 MESH68 face points [x, y], 52 blendshapes
 *     sorted by index, every number rounded to 4 decimals (r4) exactly like the JS;
 *   * the same full-frame hand fill (phase 4: `fillHands` / `assignFill`, the same rules and pauses, `fl` flags) — the hand extractor itself
 *     is not changed, only ported;
 *   * hand recovery stays OFF, as in the web (it cost p95 64 → 216 ms per frame for ≤ 1 point of hands).
 * The extractor never sees anything but upright, unmirrored RGBA bitmaps (the camera's own view, like a webcam frame in the browser).
 */
class Extractor(private val ctx: Context, prefer: String = "auto", private val fillOn: Boolean = true) {
    companion object {
        const val TAG = "ThaiSLM.edge"
        val MESH68 = intArrayOf(127, 234, 93, 132, 58, 172, 136, 150, 152, 379, 365, 397, 288, 361, 323, 454, 356,
            70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
            168, 197, 5, 4, 75, 97, 2, 326, 305,
            33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
            61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
            78, 82, 13, 312, 308, 317, 14, 87)
        /** Math.round(v * 1e4) / 1e4 of JS (round half up), on the float32 value widened to double — the same digits the web sends. */
        fun r4(v: Float): Double = Math.floor(v.toDouble() * 1e4 + 0.5) / 1e4

        // Frame vector layout (Float64Array to Dart; doubles so the r4 values stay exact): header 8, then fixed slots.
        const val H = 8
        const val POSE = H                 // 33 × 4
        const val LH = POSE + 33 * 4       // 21 × 3
        const val RH = LH + 63
        const val FACE = RH + 63           // 68 × 2
        const val BS = FACE + 136          // 52
        const val SIZE = BS + 52
    }

    /** One packed frame (web LmFrame): presence counts in the header, the points in fixed slots. */
    class Frame(val t: Double) {
        val v = DoubleArray(SIZE)
        var nPose = 0; var nL = 0; var nR = 0; var nFace = 0; var nBs = 0
        var flL = 0; var flR = 0
        fun pose(i: Int, k: Int) = v[POSE + 4 * i + k]
        fun lh(i: Int, k: Int) = v[LH + 3 * i + k]
        fun rh(i: Int, k: Int) = v[RH + 3 * i + k]
        fun toArray(): DoubleArray {
            v[0] = t; v[1] = nPose.toDouble(); v[2] = nL.toDouble(); v[3] = nR.toDouble(); v[4] = nFace.toDouble(); v[5] = nBs.toDouble()
            v[6] = flL.toDouble(); v[7] = flR.toDouble()
            return v
        }
    }

    var delegate = "CPU"; private set
    private var lm: HolisticLandmarker? = null
    private var faceLm: HolisticLandmarker? = null       // GPU+CPU: the blendshapes' CPU landmarker
    private var faceN = 0
    private var fill: HandLandmarker? = null
    private var lastT = -1L
    private var offset = 0L                // each stream's clock starts after the previous one (VIDEO mode: timestamps only increase)
    private var fillT = 0L; private var fillIdle = 0; private var fillSkip = 0
    var holisticMs = 0.0; private set
    var fillMs = 0.0; private set
    var emptyN = 0                         // frames the graph answered with no output (diagnostics)

    init {
        val wantGpu = prefer == "gpu" || prefer == "auto"
        if (wantGpu) {
            try {
                val l = make(Delegate.GPU)
                if (works(l)) { lm = l; delegate = "GPU" } else l.close()
            } catch (e: Throwable) { Log.w(TAG, "GPU holistic unavailable: ${e.message?.take(160)}") }
            if (lm == null) {
                // the web's "GPU+CPU": some GPUs cannot run the blendshape net → Holistic on the GPU without blendshapes, the expressions
                // from a CPU Holistic every 8th frame that has a face (worker: faceN++ % 8)
                try {
                    val l = make(Delegate.GPU, blendshapes = false)
                    if (works(l)) { lm = l; faceLm = make(Delegate.CPU); delegate = "GPU+CPU" } else l.close()
                } catch (e: Throwable) { Log.w(TAG, "GPU holistic (no blendshapes) unavailable: ${e.message?.take(160)}") }
            }
        }
        if (lm == null) { lm = make(Delegate.CPU); delegate = "CPU" }
        if (fillOn) {
            // the web tries GPU then CPU for the fill; the GPU belongs to Holistic when it got it (two GPU graphs fight on phones) → the fill follows
            for (d in if (delegate == "GPU") listOf(Delegate.GPU, Delegate.CPU) else listOf(Delegate.CPU)) {
                try { fill = makeFill(d); break } catch (e: Throwable) { Log.w(TAG, "hand fill ($d) unavailable: ${e.message}") }
            }
        }
        Log.i(TAG, "extractor ready: holistic=$delegate fill=${fill != null}")
    }

    private fun make(d: Delegate, blendshapes: Boolean = true): HolisticLandmarker = HolisticLandmarker.createFromOptions(ctx,
        HolisticLandmarker.HolisticLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("holistic_landmarker.task").setDelegate(d).build())
            .setRunningMode(RunningMode.VIDEO)
            .setOutputFaceBlendshapes(blendshapes)
            .setMinPoseDetectionConfidence(0.5f)
            .setMinPosePresenceConfidence(0.5f)
            .setMinHandLandmarksConfidence(0.5f)
            .build())

    private fun makeFill(d: Delegate): HandLandmarker = HandLandmarker.createFromOptions(ctx,
        HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").setDelegate(d).build())
            .setRunningMode(RunningMode.VIDEO).setNumHands(2)
            .setMinHandDetectionConfidence(0.4f).setMinHandPresenceConfidence(0.4f).setMinTrackingConfidence(0.4f)
            .build())

    /** Some GPU drivers build the graph and then fail on the first frame: test one before trusting it (as the web does). */
    private fun works(l: HolisticLandmarker): Boolean = try {
        val b = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        l.detectForVideo(BitmapImageBuilder(b).build(), 1); b.recycle(); true
    } catch (e: Throwable) { Log.w(TAG, "GPU test frame failed: ${e.message}"); false }

    fun close() {
        try { lm?.close() } catch (_: Throwable) {}
        try { faceLm?.close() } catch (_: Throwable) {}
        try { fill?.close() } catch (_: Throwable) {}
        try { recovery?.close() } catch (_: Throwable) {}
        recovery = null
        lm = null; fill = null; faceLm = null
    }

    /** New stream (a new camera session / file): VIDEO-mode timestamps must keep increasing, the fill's pauses restart. */
    fun reset() { recovery?.reset(); fillIdle = 0; fillSkip = 0; faceN = 0; offset = if (lastT >= 0) lastT + 1000 else 0; fillT = max(fillT, offset) }

    private var recovery: HandRecovery? = null

    /** One upright RGBA frame at time tMs (any clock, increasing) → its landmarks.
     *  server = read a video FILE the way the server's video path does (modules/mediapipe_pose.Holistic: hand recovery ON, then the full-frame
     *  fill on every frame with a missing side, no pause); false = the web's camera path (no recovery, fill with its pauses). */
    fun detect(bmp: Bitmap, tMs: Double, server: Boolean = false): Frame? {
        val l = lm ?: return null
        val ts = max(offset + tMs.roundToLong(), lastT + 1); lastT = ts
        val img = BitmapImageBuilder(bmp).build()
        val t0 = System.nanoTime()
        val r = try { l.detectForVideo(img, ts) } catch (e: RuntimeException) {
            // the Android sync API throws "Packet is empty" when the graph produced no output for the frame (nobody in view); the web's
            // callback API gets an empty result there → the same empty frame (pose [], hands [], face [], bs [])
            holisticMs = (System.nanoTime() - t0) / 1e6
            if (e.message?.contains("Packet is empty") != true) throw e
            emptyN++
            return Frame(tMs)
        }
        holisticMs = (System.nanoTime() - t0) / 1e6
        val f = Frame(tMs)
        r.poseLandmarks().forEachIndexed { i, p ->
            if (i < 33) { f.v[POSE + 4 * i] = r4(p.x()); f.v[POSE + 4 * i + 1] = r4(p.y()); f.v[POSE + 4 * i + 2] = r4(p.z())
                f.v[POSE + 4 * i + 3] = r4(p.visibility().orElse(1f)) }
        }
        f.nPose = if (r.poseLandmarks().size >= 33) 33 else 0
        f.nL = putHand(f, LH, r.leftHandLandmarks())
        f.nR = putHand(f, RH, r.rightHandLandmarks())
        val fl = r.faceLandmarks()
        if (fl.size >= 468) { MESH68.forEachIndexed { k, i -> f.v[FACE + 2 * k] = r4(fl[i].x()); f.v[FACE + 2 * k + 1] = r4(fl[i].y()) }; f.nFace = 68 }
        val cats = r.faceBlendshapes().orElse(null)
        if (cats != null && cats.isNotEmpty()) {
            val s = cats.sortedBy { it.index() }
            s.forEachIndexed { k, c -> if (k < 52) f.v[BS + k] = r4(c.score()) }
            f.nBs = minOf(52, s.size)
        }
        val fl2 = faceLm
        if (fl2 != null && f.nFace == 68 && faceN++ % 8 == 0) {
            try {
                val g = fl2.detectForVideo(img, ts).faceBlendshapes().orElse(null)
                if (g != null && g.isNotEmpty()) {
                    g.sortedBy { it.index() }.forEachIndexed { k, c -> if (k < 52) f.v[BS + k] = r4(c.score()) }
                    f.nBs = minOf(52, g.size)
                }
            } catch (_: RuntimeException) { /* no face on the CPU pass: no expressions this frame */ }
        }
        val t1 = System.nanoTime()
        if (server) {
            try { (recovery ?: HandRecovery(ctx).also { recovery = it }).apply(bmp, f) } catch (e: Throwable) { Log.w(TAG, "recovery: ${e.message}") }
        }
        try { fillHands(img, f, bmp.width, bmp.height, ts, pause = !server) } catch (e: Throwable) { /* never let the fill break a frame */ }
        fillMs = (System.nanoTime() - t1) / 1e6
        return f                                                                   // the web packs empty frames too (pose [] …)
    }

    private fun putHand(f: Frame, at: Int, h: List<NormalizedLandmark>): Int {
        if (h.size != 21) return 0
        h.forEachIndexed { j, p -> f.v[at + 3 * j] = r4(p.x()); f.v[at + 3 * j + 1] = r4(p.y()); f.v[at + 3 * j + 2] = r4(p.z()) }
        return 21
    }

    // ------------------------------------------------------------------------------------------------ full-frame hand fill (worker fillHands)
    private fun fillHands(img: com.google.mediapipe.framework.image.MPImage, f: Frame, W: Int, H: Int, t: Long, pause: Boolean = true) {
        val fl = fill ?: return
        if (f.nL == 21 && f.nR == 21) return
        if (pause && fillSkip > 0) { fillSkip--; return }
        fillT = max(fillT + 1, t)
        val r = fl.detectForVideo(img, fillT)
        val cands = r.landmarks().map { h -> Array(h.size) { j -> doubleArrayOf(r4(h[j].x()), r4(h[j].y()), r4(h[j].z())) } }.filter { it.size == 21 }
        val n = if (cands.isNotEmpty()) assignFill(f, cands, W, H) else 0
        if (n > 0) { fillIdle = 0; return }
        if (!pause) return                                                  // the server's HandFill looks on every such frame
        fillIdle++; if (fillIdle >= 3) { fillSkip = 2; fillIdle = 0 }      // nothing to add: look again every 3rd frame
    }

    private fun handOf(f: Frame, left: Boolean): Array<DoubleArray>? {
        val n = if (left) f.nL else f.nR
        if (n != 21) return null
        val at = if (left) LH else RH
        return Array(21) { j -> doubleArrayOf(f.v[at + 3 * j], f.v[at + 3 * j + 1], f.v[at + 3 * j + 2]) }
    }

    private fun sizeOf(p: List<DoubleArray>): Double {
        var x0 = 1e9; var y0 = 1e9; var x1 = -1e9; var y1 = -1e9
        for (q in p) { x0 = minOf(x0, q[0]); y0 = minOf(y0, q[1]); x1 = maxOf(x1, q[0]); y1 = maxOf(y1, q[1]) }
        return max(x1 - x0, y1 - y0)
    }

    /** The same hand when the 21 points coincide on average (< 0.25 hand size); wrists alone are not enough. */
    private fun sameHand(a: Array<DoubleArray>, b: Array<DoubleArray>, W: Int, H: Int): Boolean {
        val pb = b.map { doubleArrayOf(it[0] * W, it[1] * H) }; val pa = a.map { doubleArrayOf(it[0] * W, it[1] * H) }
        var d = 0.0
        for (j in 0 until 21) d += hypot(pa[j][0] - pb[j][0], pa[j][1] - pb[j][1])
        return d / 21 < 0.25 * max(sizeOf(pb), 1.0)
    }

    /** worker assignFill (= modules/hand_recovery.assign_fill): a candidate fills a missing side when its wrist is the closest to that pose wrist. */
    private fun assignFill(f: Frame, cands: List<Array<DoubleArray>>, W: Int, H: Int, k: Double = 1.0): Int {
        if (f.nPose < 33 || !(f.pose(11, 3) > 0) || !(f.pose(12, 3) > 0)) return 0
        val sw = hypot((f.pose(11, 0) - f.pose(12, 0)) * W, (f.pose(11, 1) - f.pose(12, 1)) * H)
        if (!(sw > 0)) return 0
        val hands = arrayOf(handOf(f, true), handOf(f, false))         // 0 = L, 1 = R
        val had = arrayOf(hands[0] != null, hands[1] != null)
        val wrist = intArrayOf(15, 16)
        val used = HashSet<Int>()
        var n = 0
        for (s in 0..1) {
            if (hands[s] != null) continue
            val o = 1 - s
            val oh = hands[o]
            var best = -1; var bd = 1e9
            cands.forEachIndexed { j, c ->
                if (used.contains(j) || (oh != null && sameHand(c, oh, W, H))) return@forEachIndexed
                val wd = hypot((c[0][0] - f.pose(wrist[s], 0)) * W, (c[0][1] - f.pose(wrist[s], 1)) * H) / sw
                val od = hypot((c[0][0] - f.pose(wrist[o], 0)) * W, (c[0][1] - f.pose(wrist[o], 1)) * H) / sw
                if (wd < bd && (wd <= od || oh != null)) { best = j; bd = wd }
            }
            if (best >= 0 && bd <= k) { hands[s] = cands[best]; used.add(best); n++ }
        }
        if (n > 0) {
            f.flL = if (!had[0] && hands[0] != null) 1 else 0
            f.flR = if (!had[1] && hands[1] != null) 1 else 0
            for (s in 0..1) {
                val h = hands[s] ?: continue
                if (had[s]) continue
                val at = if (s == 0) LH else RH
                for (j in 0 until 21) { f.v[at + 3 * j] = h[j][0]; f.v[at + 3 * j + 1] = h[j][1]; f.v[at + 3 * j + 2] = h[j][2] }
                if (s == 0) f.nL = 21 else f.nR = 21
            }
        }
        return n
    }
}
