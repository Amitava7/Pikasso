package com.pikasso.core.identity

import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Does a rendered face keep the original's beard, or lack of one?
 *
 * Judging "has a beard" from one photo is unreliable (a shadow under the chin
 * looks like stubble), but comparing the same region before and after a swap
 * is not: the swapper keeps the photo's lighting, so what changes there is the
 * hair. Both crops must be aligned to the ArcFace 128 layout (InSwapper's own
 * input and output). The cost combines how much darker and how much more
 * textured the moustache, chin and jaw are than the upper cheeks, before
 * versus after; 0 means unchanged.
 */
object FacialHair {

    /** Above this the render has clearly gained or lost facial hair. */
    const val TOLERANCE = 0.35f

    private const val SIZE = 128

    // Regions in ArcFace-128 crop pixels: x0, x1, y0, y1 (exclusive ends).
    private val BEARD = arrayOf(
        intArrayOf(50, 78, 76, 88), // moustache
        intArrayOf(52, 76, 104, 120), // chin
        intArrayOf(26, 38, 92, 110), // left jaw
        intArrayOf(90, 102, 92, 110), // right jaw
    )
    private val CHEEKS = arrayOf(intArrayOf(32, 46, 58, 70), intArrayOf(82, 96, 58, 70))

    fun cost(before: FloatImage, after: FloatImage): Float {
        require(before.width == SIZE && before.height == SIZE && after.width == SIZE && after.height == SIZE)
        val (d0, t0) = features(before)
        val (d1, t1) = features(after)
        return abs(d1 - d0) * 3f + abs(t1 - t0)
    }

    /** (darkness of the beard regions relative to the cheeks, log texture ratio). */
    internal fun features(img: FloatImage): Pair<Float, Float> {
        val y = ImageOps.luma(img)
        val blur = ImageOps.gaussianBlur(y, 1.0f)
        val beard = stats(y, blur, BEARD)
        val cheeks = stats(y, blur, CHEEKS)
        val dark = (cheeks.first - beard.first) / max(cheeks.first, 1f)
        val texture = ln(max(beard.second, 0.3f) / max(cheeks.second, 0.3f))
        return dark to texture
    }

    /** Mean luma and high-pass standard deviation over the rectangles. */
    private fun stats(y: FloatImage, blur: FloatImage, rects: Array<IntArray>): Pair<Float, Float> {
        var n = 0
        var sum = 0.0
        var hs = 0.0
        var hs2 = 0.0
        for (r in rects) for (yy in r[2] until r[3]) for (xx in r[0] until r[1]) {
            val i = yy * SIZE + xx
            val v = y.data[i]
            val h = v - blur.data[i]
            sum += v; hs += h; hs2 += h * h; n++
        }
        val mean = (sum / n).toFloat()
        val hm = hs / n
        return mean to sqrt(max(0.0, hs2 / n - hm * hm)).toFloat()
    }
}
