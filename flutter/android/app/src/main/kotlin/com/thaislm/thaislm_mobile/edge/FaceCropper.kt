package com.thaislm.thaislm_mobile.edge

import android.graphics.Bitmap
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The face branch's picture, cut on the phone (port of webapp/web/lib/expression.ts ExpressionModel.crop): the square box from the 68 face
 * points (centre moved up by shift_up of the face height, side = larger extent × scale; modules/face_fer.crop_box), resampled to 96 × 96 by
 * area averaging (outside the picture = edge pixels, as the server's BORDER_REPLICATE), then 48 × 48 from the 96 picture (as the web draws
 * its 48 canvas from the 96 one); gray = round(0.299 R + 0.587 G + 0.114 B). Plus the hand-over-face share (`occ`) and the 68 points in
 * camera pixels (`pts`, the brow-furrow cue). Only the face branch reads these (late fusion); the sign path never does.
 */
object FaceCropper {
    class Crop(val g: ByteArray, val g96: ByteArray, val side: Double, val occ: Double, val pts: DoubleArray)

    fun crop(bmp: Bitmap, f: Extractor.Frame, scale: Double, shiftUp: Double): Crop? {
        if (f.nFace != 68) return null
        val W = bmp.width; val H = bmp.height
        var x0 = 1.0; var y0 = 1.0; var x1 = 0.0; var y1 = 0.0
        for (k in 0 until 68) {
            val x = f.v[Extractor.FACE + 2 * k]; val y = f.v[Extractor.FACE + 2 * k + 1]
            x0 = min(x0, x); y0 = min(y0, y); x1 = max(x1, x); y1 = max(y1, y)
        }
        val cx = (x0 + x1) / 2 * W
        val cy = ((y0 + y1) / 2 - (y1 - y0) * shiftUp) * H
        val side = max((x1 - x0) * W, (y1 - y0) * H) * scale
        if (!(side > 24)) return null
        val bx = cx - side / 2; val by = cy - side / 2
        // the source region (clamped) once, as gray
        val sx0 = max(0, floor(bx).toInt()); val sy0 = max(0, floor(by).toInt())
        val sx1 = min(W - 1, ceil(bx + side).toInt()); val sy1 = min(H - 1, ceil(by + side).toInt())
        if (sx1 < sx0 || sy1 < sy0) return null
        val rw = sx1 - sx0 + 1; val rh = sy1 - sy0 + 1
        val px = IntArray(rw * rh)
        bmp.getPixels(px, 0, rw, sx0, sy0, rw, rh)
        val gray = FloatArray(px.size)
        for (i in px.indices) {
            val c = px[i]
            gray[i] = (0.299f * ((c shr 16) and 255) + 0.587f * ((c shr 8) and 255) + 0.114f * (c and 255))
        }
        fun at(x: Int, y: Int): Float {                        // replicate border
            val xx = min(max(x, 0), W - 1) - sx0; val yy = min(max(y, 0), H - 1) - sy0
            return gray[min(max(yy, 0), rh - 1) * rw + min(max(xx, 0), rw - 1)]
        }
        val n = 96
        val step = side / n
        val k = min(6, max(1, ceil(step).toInt()))             // samples per output pixel side (area average)
        val g96f = FloatArray(n * n)
        for (oy in 0 until n) for (ox in 0 until n) {
            var s = 0f
            for (a in 0 until k) for (b in 0 until k) {
                val x = bx + (ox + (b + 0.5) / k) * step; val y = by + (oy + (a + 0.5) / k) * step
                s += at(floor(x).toInt(), floor(y).toInt())
            }
            g96f[oy * n + ox] = s / (k * k)
        }
        val g96 = ByteArray(n * n) { g96f[it].roundToInt().coerceIn(0, 255).toByte() }
        val g = ByteArray(48 * 48)
        for (oy in 0 until 48) for (ox in 0 until 48) {
            val i = 2 * oy * n + 2 * ox
            g[oy * 48 + ox] = ((g96f[i] + g96f[i + 1] + g96f[i + n] + g96f[i + n + 1]) / 4f).roundToInt().coerceIn(0, 255).toByte()
        }
        // hand over the face: share of a hand's points inside the (padded) face box
        var occ = 0.0
        for ((cnt, at0) in listOf(f.nL to Extractor.LH, f.nR to Extractor.RH)) {
            if (cnt != 21) continue
            var m = 0
            for (j in 0 until 21) {
                val x = f.v[at0 + 3 * j]; val y = f.v[at0 + 3 * j + 1]
                if (x > x0 - 0.05 && x < x1 + 0.05 && y > y0 - 0.1 && y < y1 + 0.05) m++
            }
            occ = max(occ, m / 21.0)
        }
        val pts = DoubleArray(136) { i ->
            val v = f.v[Extractor.FACE + i] * (if (i % 2 == 0) W else H)
            Math.floor(v * 10 + 0.5) / 10
        }
        return Crop(g, g96, side.roundToInt().toDouble(), Math.floor(occ * 100 + 0.5) / 100, pts)
    }
}
