package com.thaislm.thaislm_mobile.edge

import android.graphics.Bitmap
import kotlin.math.floor
import kotlin.math.min

/**
 * The server's video-frame preparation, reproduced for the phone's UPLOAD mode (modules/mediapipe_pose.extract reads frames with OpenCV):
 *
 *  1. Down-scaling by pixel-area averaging = cv2.resize(..., INTER_AREA) for frames larger than 1280 px: each output pixel is the
 *     coverage-weighted mean of the source pixels under it (exact fractional weights, separable). Measured on the host with the same
 *     MediaPipe graph: a bilinear resize instead moved the pose points by ~11 px (1280 × 720) and changed words on iPhone clips.
 *  2. Colours: Android's frame decoder turns HD video (≥ 1280 × 720) into RGB with the BT.709 matrix; OpenCV / FFmpeg always use BT.601.
 *     Measured on the host (an iPhone 1080p clip): 601 vs 709 decodings differ by ~0.9 gray levels on average but move the pose points by
 *     16.5 px. The phone re-expresses its BT.709 RGB the way BT.601 reads the same YCbCr: RGB601 = M · RGB709 (limited range, linear).
 *
 * Both run in one pass on the decoder thread with reused buffers (no per-frame allocations but the output bitmap).
 */
object AreaResize {
    private val M709to601 = floatArrayOf(0.913600f, 0.078478f, 0.007922f, -0.105040f, 1.172167f, -0.067127f, 0.009578f, 0.032222f, 0.958200f)
    private val ID = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

    private class Tab(val start: IntArray, val count: IntArray, val idx: IntArray, val w: FloatArray)
    private val tabs = HashMap<Long, Tab>()
    private val bufs = ThreadLocal<Array<Any?>>()          // [IntArray src pixels, FloatArray rows, IntArray out]

    private fun table(src: Int, dst: Int): Tab = synchronized(tabs) {
        tabs.getOrPut(src.toLong() shl 32 or dst.toLong()) {
            val scale = src.toDouble() / dst
            val start = IntArray(dst); val count = IntArray(dst)
            val idx = ArrayList<Int>(); val w = ArrayList<Float>()
            for (d in 0 until dst) {
                val a = d * scale; val b = min((d + 1) * scale, src.toDouble())
                start[d] = idx.size
                var s = floor(a).toInt()
                while (s < b && s < src) {
                    val cover = min(b, s + 1.0) - maxOf(a, s.toDouble())
                    if (cover > 1e-9) { idx.add(s); w.add((cover / (b - a)).toFloat()) }
                    s++
                }
                count[d] = idx.size - start[d]
            }
            Tab(start, count, idx.toIntArray(), w.toFloatArray())
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun <T> buf(i: Int, n: Int, make: (Int) -> T, size: (T) -> Int): T {
        val b = bufs.get() ?: arrayOfNulls<Any?>(3).also { bufs.set(it) }
        val cur = b[i] as T?
        if (cur != null && size(cur) >= n) return cur
        return make(n).also { b[i] = it }
    }

    private fun clamp8(v: Float): Int { val r = (v + 0.5f).toInt(); return if (r < 0) 0 else if (r > 255) 255 else r }

    /** src → dw × dh (area mean; dw/dh = src size = no resize), with the BT.709 → BT.601 colour change when [to601]. */
    fun prepare(src: Bitmap, dw: Int, dh: Int, to601: Boolean): Bitmap {
        val sw = src.width; val sh = src.height
        val px = buf(0, sw * sh, { IntArray(it) }, { it.size }); src.getPixels(px, 0, sw, 0, 0, sw, sh)
        val m = if (to601) M709to601 else ID
        val out = buf(2, dw * dh, { IntArray(it) }, { it.size })
        if (sw == dw && sh == dh) {
            for (i in 0 until sw * sh) {
                val c = px[i]; val r = ((c shr 16) and 255).toFloat(); val g = ((c shr 8) and 255).toFloat(); val b = (c and 255).toFloat()
                out[i] = (255 shl 24) or (clamp8(m[0] * r + m[1] * g + m[2] * b) shl 16) or (clamp8(m[3] * r + m[4] * g + m[5] * b) shl 8) or
                    clamp8(m[6] * r + m[7] * g + m[8] * b)
            }
            return Bitmap.createBitmap(out, 0, dw, dw, dh, Bitmap.Config.ARGB_8888)
        }
        val tx = table(sw, dw); val ty = table(sh, dh)
        val rows = buf(1, sh * dw * 3, { FloatArray(it) }, { it.size })
        for (y in 0 until sh) {                                         // pass 1: rows
            val o = y * sw
            for (x in 0 until dw) {
                var r = 0f; var g = 0f; var b = 0f
                val s0 = tx.start[x]
                for (k in 0 until tx.count[x]) {
                    val c = px[o + tx.idx[s0 + k]]; val wt = tx.w[s0 + k]
                    r += wt * ((c shr 16) and 255); g += wt * ((c shr 8) and 255); b += wt * (c and 255)
                }
                val q = (y * dw + x) * 3
                rows[q] = r; rows[q + 1] = g; rows[q + 2] = b
            }
        }
        for (y in 0 until dh) {                                         // pass 2: columns (+ colour) → 8-bit
            val s0 = ty.start[y]
            for (x in 0 until dw) {
                var r = 0f; var g = 0f; var b = 0f
                for (k in 0 until ty.count[y]) {
                    val q = (ty.idx[s0 + k] * dw + x) * 3; val wt = ty.w[s0 + k]
                    r += wt * rows[q]; g += wt * rows[q + 1]; b += wt * rows[q + 2]
                }
                out[y * dw + x] = (255 shl 24) or (clamp8(m[0] * r + m[1] * g + m[2] * b) shl 16) or (clamp8(m[3] * r + m[4] * g + m[5] * b) shl 8) or
                    clamp8(m[6] * r + m[7] * g + m[8] * b)
            }
        }
        return Bitmap.createBitmap(out, 0, dw, dw, dh, Bitmap.Config.ARGB_8888)
    }
}
