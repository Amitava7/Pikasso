package com.pikasso.core.identity

import com.pikasso.core.composite.FaceParser
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * A face's skin tone: the CIE L*a*b* of its lit cheeks and forehead (skin
 * from face parsing, above the nose tip, clear of beard and glasses frames;
 * lightness at the 70th percentile, colour the median of the lighter half).
 * Used to pick synthetic donors of the same complexion and to reject new faces
 * that come out much lighter or darker than the original.
 */
object SkinTone {

    /** Donors and new faces further than this (see [distance]) do not match the skin tone. */
    const val MATCH = 2.2f

    /**
     * [crop] RGB 0..255 in a face's work space, [labels] its parse, [keypoints]
     * the five landmarks in crop pixels, [exclude] a soft mask of pixels not
     * to count (beard, frames). Null when too little skin shows.
     */
    fun measure(crop: FloatImage, labels: ByteArray, keypoints: FloatArray, exclude: FloatImage? = null): FloatArray? {
        val w = crop.width
        val p = crop.plane
        val eyeY = (keypoints[1] + keypoints[3]) / 2f
        val noseY = keypoints[5]
        val top = eyeY - 0.6f * abs(noseY - eyeY)
        val lab = ImageOps.rgbToLab(crop)
        val idx = ArrayList<Int>()
        for (i in 0 until p) {
            if (labels[i].toInt() != FaceParser.SKIN) continue
            val y = (i / w).toFloat()
            if (y < top || y > noseY) continue
            if (exclude != null && exclude.data[i] > 0.3f) continue
            idx += i
        }
        if (idx.size < 150 * (w / 512f) * (w / 512f)) return null
        // The lit skin is the skin tone people see: shadows (a hat brim, a dark side) pull a
        // plain median far too dark. Lightness from the 70th percentile, colour from the lit half.
        val ls = idx.map { lab.data[it] }.sorted()
        val lightness = ls[((ls.size - 1) * LIT_PERCENTILE).toInt()]
        val half = ls[ls.size / 2]
        val lit = idx.filter { lab.data[it] >= half }
        return floatArrayOf(lightness, median(lit.map { lab.data[p + it] }), median(lit.map { lab.data[2 * p + it] }))
    }

    private const val LIT_PERCENTILE = 0.7f

    /**
     * Distance between two skin tones: L* in units of 10, a* and b* in units
     * of 6. Between two black-and-white tones only lightness is compared;
     * between a black-and-white and a colour one, lightness plus a penalty.
     */
    fun distance(a: FloatArray, b: FloatArray): Float {
        val dl = (a[0] - b[0]) / 10f
        val greyA = chroma(a) < GREY
        val greyB = chroma(b) < GREY
        if (greyA && greyB) return abs(dl)
        if (greyA || greyB) return abs(dl) + 1f
        val da = (a[1] - b[1]) / 6f
        val db = (a[2] - b[2]) / 6f
        return sqrt(dl * dl + da * da + db * db)
    }

    private const val GREY = 3f

    private fun chroma(t: FloatArray) = sqrt(t[1] * t[1] + t[2] * t[2])

    private fun median(v: List<Float>): Float {
        val s = v.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2f
    }
}
