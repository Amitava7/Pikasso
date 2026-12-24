package com.pikasso.core.composite

import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.tanh

/**
 * Real skin for the new face. Swappers and restorers work at 128 and 512
 * pixels and smooth skin into plastic, so the photo's own skin detail (pores,
 * marks, fine lines, sensor noise) is laid back over it: the original split
 * into a smooth part and a detail part, and only the detail part carried over.
 *
 * Detail is a ratio (a log difference), so it keeps its strength on skin that
 * came out lighter or darker, and it is softly limited, so outlines of the
 * original's features (nostrils, creases) do not ghost through.
 */
object SkinTexture {

    /** [sigma]: coarsest detail kept, in pixels of a 512 work space. [limit]: largest detail, as a log ratio. */
    class Config(val strength: Float, val sigma: Float, val limit: Float)

    /**
     * Where the original shows bare skin, 0..1: skin and nose, clear of eyes,
     * brows, lips and hair, minus [notSkin] (beard and glasses frames).
     */
    fun weights(skin: FloatImage, notSkin: FloatImage?): FloatImage {
        val s = skin.width / 512f
        val w = ImageOps.gaussianBlur(ImageOps.erode(skin, max(1, (5 * s).roundToInt())), 2.5f * s)
        if (notSkin != null) for (i in w.data.indices) w.data[i] *= 1f - notSkin.data[i].coerceIn(0f, 1f)
        return w
    }

    /**
     * [face] with [original]'s detail finer than [Config.sigma] added where
     * [weights] says there is skin. Pores go over everywhere; the coarser part
     * (marks, lines) only where the original is not turning sharply from light
     * to shadow, because the edge of a nose or a cheek is shape, not texture,
     * and the new face has its own.
     */
    fun transfer(face: FloatImage, original: FloatImage, weights: FloatImage, config: Config): FloatImage {
        if (config.strength <= 0f) return face
        val scale = face.width / 512f
        val log = log(original)
        val fine = smoothInside(log, weights, min(FINE_SIGMA, config.sigma) * scale)
        val out = face.copy().also { apply(it, original, fine, weights, config) }
        if (config.sigma <= FINE_SIGMA) return out
        val coarse = smoothInside(log, weights, config.sigma * scale)
        val p = face.plane
        val edge = ImageOps.gaussianBlur(
            FloatImage(face.width, face.height, 1, FloatArray(p) { i -> abs(fine.data[p + i] - coarse.data[p + i]) }), EDGE_BLUR * scale,
        )
        for (i in 0 until p) {
            val calm = ((EDGE_HIGH - edge.data[i]) / (EDGE_HIGH - EDGE_LOW)).coerceIn(0f, 1f)
            val w = weights.data[i] * config.strength * calm
            if (w <= 0.003f) continue
            for (c in 0 until 3) {
                val j = c * p + i
                val limited = config.limit * tanh((fine.data[j] - coarse.data[j]) / config.limit)
                out.data[j] = ((out.data[j] + OFFSET) * exp(w * limited) - OFFSET).coerceIn(0f, 255f)
            }
        }
        return out
    }

    /**
     * Adds to [face] what [original] shows beyond [coarse], the same picture at
     * the work space's resolution: the finest detail of a photo larger than it.
     * [coarse] is overwritten.
     */
    fun addFinest(face: FloatImage, original: FloatImage, coarse: FloatImage, weights: FloatImage, config: Config) {
        // In place: on a large selfie each of these images is tens of megabytes.
        for (i in coarse.data.indices) coarse.data[i] = ln(max(0f, coarse.data[i]) + OFFSET)
        apply(face, original, coarse, weights, config)
    }

    private fun apply(face: FloatImage, original: FloatImage, smoothLog: FloatImage, weights: FloatImage, config: Config) {
        val p = face.plane
        for (c in 0 until 3) for (i in 0 until p) {
            val w = weights.data[i] * config.strength
            if (w <= 0.003f) continue
            val j = c * p + i
            val detail = ln(max(0f, original.data[j]) + OFFSET) - smoothLog.data[j]
            val limited = config.limit * tanh(detail / config.limit)
            face.data[j] = ((face.data[j] + OFFSET) * exp(w * limited) - OFFSET).coerceIn(0f, 255f)
        }
    }

    /** A blur that averages skin with skin only, so nearby brows, hair and beard leave no halo in the detail. */
    private fun smoothInside(img: FloatImage, weights: FloatImage, sigma: Float): FloatImage {
        val p = img.plane
        val weighted = FloatImage(img.width, img.height, 3, FloatArray(3 * p) { img.data[it] * weights.data[it % p] })
        val num = ImageOps.gaussianBlur(weighted, sigma)
        val den = ImageOps.gaussianBlur(weights, sigma)
        for (c in 0 until 3) for (i in 0 until p) {
            val d = den.data[i]
            num.data[c * p + i] = if (d > 0.02f) num.data[c * p + i] / d else img.data[c * p + i]
        }
        return num
    }

    private fun log(img: FloatImage) =
        FloatImage(img.width, img.height, 3, FloatArray(3 * img.plane) { ln(max(0f, img.data[it]) + OFFSET) })

    /** Pores and noise are finer than this (pixels at 512). */
    private const val FINE_SIGMA = 2.5f

    /** Local contrast (log ratio) below which skin counts as flat, and above which it is a shape edge. */
    private const val EDGE_LOW = 0.04f
    private const val EDGE_HIGH = 0.10f
    private const val EDGE_BLUR = 5f

    /** Keeps the ratio sane in deep shadow. */
    private const val OFFSET = 12f
}
