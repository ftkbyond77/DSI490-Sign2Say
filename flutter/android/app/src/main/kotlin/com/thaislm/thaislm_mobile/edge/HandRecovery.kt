package com.thaislm.thaislm_mobile.edge

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * The server's hand recovery layer (modules/hand_recovery.HandRecovery, "method C" of lab4, ON by default in the server's video path), ported
 * rule for rule so that the phone's UPLOAD mode reads a video file the way POST /v1/translate/video does: when Holistic loses a hand whose wrist
 * is raised, a Hand Landmarker (IMAGE mode, CPU) runs on a zoomed, forearm-aligned 256 × 256 crop — where the hand just was (+ velocity), then the
 * pose wrist (every 3rd failure also a 1.5× wider crop) — and the hand is accepted only when it is convincing (handedness score ≥ 0.75, 0.6 for a
 * continuation), sits on the pose wrist (≤ 0.7 forearm, 1.4 for a continuation), has a believable size and is not the other hand. A hand that is
 * really absent is tried less and less often. No smoothing (server default), no re-acquire / detector (server defaults off).
 * The camera modes do NOT use it (the web does not: it cost p95 64 → 216 ms per frame for ≤ 1 point of hands).
 */
class HandRecovery(ctx: Context) {
    private val net: HandLandmarker = HandLandmarker.createFromOptions(ctx, HandLandmarker.HandLandmarkerOptions.builder()
        .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").setDelegate(Delegate.CPU).build())
        .setRunningMode(RunningMode.IMAGE).setNumHands(2)
        .setMinHandDetectionConfidence(0.4f).setMinHandPresenceConfidence(0.4f).setMinTrackingConfidence(0.4f).build())
    private val out = 256
    private val crop = Bitmap.createBitmap(out, out, Bitmap.Config.ARGB_8888)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    private class Prev(val lm: Array<DoubleArray>, val i: Int)
    private val prev = arrayOfNulls<Prev>(2)
    private val vel = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(0.0, 0.0))
    private val cool = intArrayOf(0, 0)
    private val fails = intArrayOf(0, 0)
    private var i = 0
    var recovered = 0; private set

    // pose indices per side (0 = L, 1 = R): wrist, elbow, pinky, index, thumb, hip
    private val WRIST = intArrayOf(15, 16); private val ELBOW = intArrayOf(13, 14); private val PINKY = intArrayOf(17, 18)
    private val INDEX = intArrayOf(19, 20); private val THUMB = intArrayOf(21, 22); private val HIP = intArrayOf(23, 24)

    fun close() { try { net.close() } catch (_: Throwable) {}; crop.recycle() }

    fun reset() {
        prev[0] = null; prev[1] = null; vel[0].fill(0.0); vel[1].fill(0.0); cool.fill(0); fails.fill(0); i = 0; recovered = 0
    }

    private fun px(lm: Array<DoubleArray>, W: Int, H: Int) = Array(lm.size) { doubleArrayOf(lm[it][0] * W, lm[it][1] * H) }
    private fun size(p: Array<DoubleArray>): Double {
        var x0 = 1e18; var y0 = 1e18; var x1 = -1e18; var y1 = -1e18
        for (q in p) { x0 = min(x0, q[0]); y0 = min(y0, q[1]); x1 = max(x1, q[0]); y1 = max(y1, q[1]) }
        return max(x1 - x0, y1 - y0)
    }

    private fun hand(f: Extractor.Frame, s: Int): Array<DoubleArray>? {
        val n = if (s == 0) f.nL else f.nR
        if (n != 21) return null
        val at = if (s == 0) Extractor.LH else Extractor.RH
        return Array(21) { j -> doubleArrayOf(f.v[at + 3 * j], f.v[at + 3 * j + 1], f.v[at + 3 * j + 2]) }
    }

    /** f is mutated: lost hands filled in where recovered. Returns the number of hands recovered on this frame. */
    fun apply(bmp: Bitmap, f: Extractor.Frame): Int {
        val W = bmp.width; val H = bmp.height
        val res = arrayOf(hand(f, 0), hand(f, 1))
        var got = 0
        for (s in 0..1) {
            if (res[s] != null) continue
            val lm = recover(bmp, f, s, res[1 - s], W, H) ?: continue
            res[s] = lm; got++
            val at = if (s == 0) Extractor.LH else Extractor.RH
            for (j in 0 until 21) for (k in 0..2) f.v[at + 3 * j + k] = Extractor.r4(lm[j][k].toFloat())
            if (s == 0) f.nL = 21 else f.nR = 21
        }
        for (s in 0..1) {
            val h = res[s] ?: continue
            val pv = prev[s]
            if (pv != null) {
                val d0 = h[0][0] * W - pv.lm[0][0] * W; val d1 = h[0][1] * H - pv.lm[0][1] * H; val n = max(i - pv.i, 1)
                vel[s][0] = 0.6 * vel[s][0] + 0.4 * d0 / n; vel[s][1] = 0.6 * vel[s][1] + 0.4 * d1 / n
            }
            prev[s] = Prev(h, i)
        }
        i++
        recovered += got
        return got
    }

    private fun recover(bmp: Bitmap, f: Extractor.Frame, s: Int, other: Array<DoubleArray>?, W: Int, H: Int): Array<DoubleArray>? {
        if (cool[s] > 0) { cool[s]--; return null }
        data class Roi(val cx: Double, val cy: Double, val side: Double, val ang: Double)
        val rois = ArrayList<Roi>()
        val pv = prev[s]
        if (pv != null && i - pv.i <= 12) {                                              // 1) where the hand just was (+ velocity)
            val p = px(pv.lm, W, H)
            var x0 = 1e18; var y0 = 1e18; var x1 = -1e18; var y1 = -1e18
            for (q in p) { x0 = min(x0, q[0]); y0 = min(y0, q[1]); x1 = max(x1, q[0]); y1 = max(y1, q[1]) }
            val n = i - pv.i
            rois.add(Roi((x0 + x1) / 2 + vel[s][0] * n, (y0 + y1) / 2 + vel[s][1] * n, max(size(p) * 2.2, 40.0), 0.0))
        }
        val pr = if (f.nPose == 33) poseRoi(f, s, W, H) else null
        if (pr != null && raised(f, s)) {                                                // 2) the pose wrist
            rois.add(Roi(pr[0], pr[1], pr[2], forearmAngle(f, s, W, H)))
            if (fails[s] % 3 == 2) rois.add(Roi(pr[0], pr[1], pr[2] * 1.5, 0.0))
        }
        val cont = pv != null && i - pv.i <= 2
        for (r in rois) {
            val M = cropTo(bmp, r.cx, r.cy, r.side, r.ang)
            val det = net.detect(BitmapImageBuilder(crop).build())
            val lms = det.landmarks()
            for (h in lms.indices) {
                val score = det.handedness().getOrNull(h)?.firstOrNull()?.score() ?: 0f
                if (score < (if (cont) 0.6f else 0.75f)) continue
                val lm = Array(lms[h].size) { j ->
                    val p = lms[h][j]
                    val x = p.x() * out; val y = p.y() * out
                    doubleArrayOf((M[0] * x + M[1] * y + M[2]) / W, (M[3] * x + M[4] * y + M[5]) / H, p.z() * out * hypot(M[0], M[3]) / W)
                }
                if (lm.size != 21) continue
                val wristSeen = f.nPose == 33 && f.pose(WRIST[s], 3) >= 0.3
                if (!plausible(lm, f, s, W, H, if (cont) 1.4 else 0.7) && !(cont && !wristSeen)) continue
                if (!sizeOk(lm, f, s, W, H)) continue
                if (other != null) {
                    val op = px(other, W, H)
                    if (hypot(lm[0][0] * W - op[0][0], lm[0][1] * H - op[0][1]) < 0.25 * size(op)) continue      // that is the other hand
                }
                fails[s] = 0
                return lm
            }
        }
        fails[s]++
        cool[s] = if (rois.isEmpty()) 0 else if (fails[s] < 3) 2 else min(2 * fails[s], 10)
        return null
    }

    /** Draws the rotated square (centre c, side s, angle ang°) into the 256 crop (border = gray 114, bilinear) → the crop→image affine. */
    private fun cropTo(bmp: Bitmap, cx: Double, cy: Double, s: Double, ang: Double): DoubleArray {
        val a = Math.toRadians(ang); val k = s / out
        val m00 = cos(a) * k; val m01 = -sin(a) * k; val m10 = sin(a) * k; val m11 = cos(a) * k
        val tx = cx - (m00 * out / 2 + m01 * out / 2); val ty = cy - (m10 * out / 2 + m11 * out / 2)
        val toImg = Matrix().apply { setValues(floatArrayOf(m00.toFloat(), m01.toFloat(), tx.toFloat(), m10.toFloat(), m11.toFloat(), ty.toFloat(), 0f, 0f, 1f)) }
        val toCrop = Matrix(); toImg.invert(toCrop)
        val c = Canvas(crop)
        c.drawColor(Color.rgb(114, 114, 114))
        c.drawBitmap(bmp, toCrop, paint)
        return doubleArrayOf(m00, m01, tx, m10, m11, ty)
    }

    private fun poseRoi(f: Extractor.Frame, s: Int, W: Int, H: Int): DoubleArray? {
        if (f.pose(WRIST[s], 3) < 0.3) return null
        fun P(j: Int) = doubleArrayOf(f.pose(j, 0) * W, f.pose(j, 1) * H)
        val w = P(WRIST[s]); val e = P(ELBOW[s])
        val tips = listOf(P(PINKY[s]), P(INDEX[s]), P(THUMB[s]))
        val tx = tips.sumOf { it[0] } / 3; val ty = tips.sumOf { it[1] } / 3
        val tipVis = (f.pose(PINKY[s], 3) + f.pose(INDEX[s], 3) + f.pose(THUMB[s], 3)) / 3
        val cx = if (tipVis > 0.3) (w[0] + tx) / 2 else w[0]; val cy = if (tipVis > 0.3) (w[1] + ty) / 2 else w[1]
        val fore = if (f.pose(ELBOW[s], 3) > 0.3) hypot(w[0] - e[0], w[1] - e[1]) else 0.0
        val sh = if (f.pose(11, 3) > 0.3 && f.pose(12, 3) > 0.3) hypot(P(11)[0] - P(12)[0], P(11)[1] - P(12)[1]) else 0.0
        val side = maxOf(1.15 * fore, 0.55 * sh, 3.2 * hypot(tx - w[0], ty - w[1]), 48.0)
        return doubleArrayOf(cx, cy, min(side, 0.9 * max(W, H)))
    }

    private fun forearmAngle(f: Extractor.Frame, s: Int, W: Int, H: Int): Double {
        if (f.pose(WRIST[s], 3) < 0.3 || f.pose(ELBOW[s], 3) < 0.3) return 0.0
        val dx = (f.pose(WRIST[s], 0) - f.pose(ELBOW[s], 0)) * W; val dy = (f.pose(WRIST[s], 1) - f.pose(ELBOW[s], 1)) * H
        return Math.toDegrees(atan2(dx, -dy))
    }

    private fun raised(f: Extractor.Frame, s: Int) = f.pose(HIP[s], 3) < 0.3 || f.pose(WRIST[s], 1) < f.pose(HIP[s], 1) + 0.05

    private fun plausible(lm: Array<DoubleArray>, f: Extractor.Frame, s: Int, W: Int, H: Int, tol: Double): Boolean {
        if (f.nPose != 33 || f.pose(WRIST[s], 3) < 0.3) return false
        val fore = if (f.pose(ELBOW[s], 3) > 0.3) hypot((f.pose(WRIST[s], 0) - f.pose(ELBOW[s], 0)) * W, (f.pose(WRIST[s], 1) - f.pose(ELBOW[s], 1)) * H)
                   else 0.15 * max(W, H)
        return hypot(lm[0][0] * W - f.pose(WRIST[s], 0) * W, lm[0][1] * H - f.pose(WRIST[s], 1) * H) <= tol * max(fore, 30.0)
    }

    private fun sizeOk(lm: Array<DoubleArray>, f: Extractor.Frame, s: Int, W: Int, H: Int): Boolean {
        val sz = size(px(lm, W, H))
        val pv = prev[s]
        if (pv != null && i - pv.i <= 12) { val e = size(px(pv.lm, W, H)); if (e > 0 && !(0.5 * e <= sz && sz <= 2.0 * e)) return false }
        if (f.nPose == 33 && f.pose(WRIST[s], 3) >= 0.3 && f.pose(ELBOW[s], 3) >= 0.3) {
            val fore = hypot((f.pose(WRIST[s], 0) - f.pose(ELBOW[s], 0)) * W, (f.pose(WRIST[s], 1) - f.pose(ELBOW[s], 1)) * H)
            if (fore > 0 && !(0.33 * fore <= sz && sz <= 1.5 * fore)) return false
        }
        return true
    }
}
