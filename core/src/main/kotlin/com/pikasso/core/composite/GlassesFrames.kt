package com.pikasso.core.composite

import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * The frames of a face's glasses, as a soft mask in its work space, so the
 * original frames can be kept over the new face.
 *
 * Face parsing labels glasses as one filled blob: frames, lenses and the eyes
 * behind them alike, and its outline often misses thin rims. Keeping the blob
 * would keep the original eyes, so only the frames are kept. Inside the blob
 * (grown a little) frames are found as thin dark or bright lines with a
 * morphological top-hat filter, plus, near the blob's outline, anything far
 * from the face's skin colour (thick acetate rims). Lens interiors only keep
 * strong thin lines (rims the blob swallowed), small specks are dropped, and
 * the eyes are always left to the new face. Dark lenses hide the eyes anyway,
 * so sunglasses are kept whole.
 */
object GlassesFrames {

    /** Glasses must cover at least this share of the work space to count. */
    const val MIN_SHARE = 0.002f

    // Tuned on the test set's glasses (thick acetate, thin metal, gold rims, sunglasses), at 512.
    private const val RIM = 9f
    private const val WIDE_TOPHAT = 8f
    private const val NARROW_TOPHAT = 4f
    private const val EDGE_CONTRAST = 14f
    private const val INNER_CONTRAST = 28f
    private const val EDGE_SKIN_DISTANCE = 4.5f
    private const val MIN_PIECE = 40f

    /**
     * [labels] are the parser's classes for [crop] (RGB 0..255). [eyes] are
     * the two eye centres in crop pixels (x0, y0, x1, y1), when known. Returns
     * null when the face wears no glasses.
     */
    fun mask(crop: FloatImage, labels: ByteArray, eyes: FloatArray?): FloatImage? {
        val w = crop.width
        val h = crop.height
        val p = w * h
        val glasses = FloatImage(w, h, 1)
        var n = 0
        for (i in 0 until p) if (labels[i].toInt() == FaceParser.GLASSES) { glasses.data[i] = 1f; n++ }
        if (n < MIN_SHARE * p) return null
        val s = w / 512f
        fun px(v: Float) = max(1, (v * s).roundToInt())

        val eyeLabels = FloatImage(w, h, 1)
        for (i in 0 until p) {
            val l = labels[i].toInt()
            if (l == FaceParser.L_EYE || l == FaceParser.R_EYE) eyeLabels.data[i] = 1f
        }
        // The glasses with rim gaps closed and whatever they enclose filled; peeling one
        // rim's width off leaves the lens interiors (rims, bridge and temples vanish).
        val union = FloatImage(w, h, 1, FloatArray(p) { max(glasses.data[it], eyeLabels.data[it]) })
        val filled = fillHoles(ImageOps.erode(ImageOps.dilate(union, px(3f)), px(3f)))
        val interior = ImageOps.erode(filled, px(RIM))
        val region = ImageOps.dilate(glasses, px(4f))

        val y = ImageOps.luma(crop)
        val wide = topHat(y, px(WIDE_TOPHAT))
        val narrow = topHat(y, px(NARROW_TOPHAT))
        val skin = SkinModel.of(crop, labels)
        val lab = ImageOps.rgbToLab(crop)
        val eyeZone = eyeZone(w, h, eyes, eyeLabels)
        val dark = sunglasses(y, labels, interior, eyeZone, skin, lab)
        if (System.getProperty("pikasso.debug") != null) println("  glasses: ${n} px labelled, sunglasses $dark")

        val frames = FloatImage(w, h, 1)
        for (i in 0 until p) {
            if (region.data[i] < 0.5f) continue
            val keep = when {
                dark -> glasses.data[i] > 0.5f
                eyeZone.data[i] > 0.5f -> false
                interior.data[i] > 0.5f -> narrow.data[i] > INNER_CONTRAST
                else -> wide.data[i] > EDGE_CONTRAST || (skin != null && skin.distance(lab, i) >= EDGE_SKIN_DISTANCE)
            }
            if (keep) frames.data[i] = 1f
        }
        val pieces = dropSmallPieces(frames, (MIN_PIECE * s * s).roundToInt().coerceAtLeast(4))
        // A touch wider than detected (anti-aliased edges), then softened.
        val soft = ImageOps.gaussianBlur(ImageOps.dilate(pieces, px(1f)), 0.8f * s)
        for (i in 0 until p) soft.data[i] = soft.data[i].coerceIn(0f, 1f)
        return soft
    }

    /** Thin-line strength: the larger of the black and white top-hats with a square window of [radius]. */
    internal fun topHat(y: FloatImage, radius: Int): FloatImage {
        val closing = ImageOps.erode(ImageOps.dilate(y, radius), radius)
        val opening = ImageOps.dilate(ImageOps.erode(y, radius), radius)
        return FloatImage(y.width, y.height, 1, FloatArray(y.plane) { max(closing.data[it] - y.data[it], y.data[it] - opening.data[it]) })
    }

    /**
     * Sunglasses: lens interiors mostly labelled glasses and either much darker
     * than the skin or unlike it altogether (tint, reflections). Their eyes are
     * hidden, so nothing is gained by redrawing behind them.
     */
    private fun sunglasses(y: FloatImage, labels: ByteArray, interior: FloatImage, eyeZone: FloatImage, skin: SkinModel?, lab: FloatImage): Boolean {
        skin ?: return false
        var n = 0
        var sum = 0.0
        var labelled = 0
        var lens = 0
        var foreign = 0
        for (i in interior.data.indices) if (interior.data[i] > 0.5f) {
            n++
            sum += y.data[i]
            if (labels[i].toInt() == FaceParser.GLASSES) labelled++
            if (eyeZone.data[i] < 0.5f) {
                lens++
                if (skin.distance(lab, i) >= 3f) foreign++
            }
        }
        if (n < 200 || labelled < 0.7 * n) return false
        return sum / n < 0.55 * skin.luma || (lens >= 200 && foreign > 0.6 * lens)
    }

    /** Ellipses around the eyes, from the eye centres (or the parser's eye labels when they are not known). */
    private fun eyeZone(w: Int, h: Int, eyes: FloatArray?, eyeLabels: FloatImage): FloatImage {
        if (eyes == null || eyes.size < 4) return ImageOps.dilate(eyeLabels, max(2, w / 128))
        val zone = FloatImage(w, h, 1)
        val iod = sqrt(((eyes[2] - eyes[0]) * (eyes[2] - eyes[0]) + (eyes[3] - eyes[1]) * (eyes[3] - eyes[1])).toDouble()).toFloat()
        // Profiles put both eye keypoints on the one visible eye; size the ellipse from the crop then.
        val ref = if (iod > w * 0.12f) iod else w * 0.22f
        val rx = ref * 0.26f
        val ry = ref * 0.15f
        for (e in 0 until 2) {
            val cx = eyes[e * 2]
            val cy = eyes[e * 2 + 1]
            val x0 = (cx - rx).toInt().coerceIn(0, w - 1)
            val x1 = (cx + rx).toInt().coerceIn(0, w - 1)
            val y0 = (cy - ry).toInt().coerceIn(0, h - 1)
            val y1 = (cy + ry).toInt().coerceIn(0, h - 1)
            for (yy in y0..y1) for (xx in x0..x1) {
                val dx = (xx - cx) / rx
                val dy = (yy - cy) / ry
                if (dx * dx + dy * dy <= 1f) zone.data[yy * w + xx] = 1f
            }
        }
        return zone
    }

    /** Sets every background pixel not connected to the border (holes inside shapes) to 1. */
    internal fun fillHoles(mask: FloatImage): FloatImage {
        val w = mask.width
        val h = mask.height
        val outside = BooleanArray(w * h)
        val stack = IntArray(w * h)
        var top = 0
        fun push(i: Int) {
            if (!outside[i] && mask.data[i] < 0.5f) { outside[i] = true; stack[top++] = i }
        }
        for (x in 0 until w) { push(x); push((h - 1) * w + x) }
        for (y in 0 until h) { push(y * w); push(y * w + w - 1) }
        while (top > 0) {
            val i = stack[--top]
            val x = i % w
            if (x > 0) push(i - 1)
            if (x < w - 1) push(i + 1)
            if (i >= w) push(i - w)
            if (i < w * (h - 1)) push(i + w)
        }
        return FloatImage(w, h, 1, FloatArray(w * h) { if (outside[it]) 0f else 1f })
    }

    /** Keeps only 8-connected pieces of at least [minSize] pixels. */
    internal fun dropSmallPieces(mask: FloatImage, minSize: Int): FloatImage {
        val w = mask.width
        val h = mask.height
        val seen = BooleanArray(w * h)
        val out = FloatImage(w, h, 1)
        val stack = IntArray(w * h)
        val piece = IntArray(w * h)
        for (start in 0 until w * h) {
            if (seen[start] || mask.data[start] < 0.5f) continue
            var top = 0
            var size = 0
            seen[start] = true
            stack[top++] = start
            while (top > 0) {
                val i = stack[--top]
                piece[size++] = i
                val x = i % w
                val y = i / w
                for (dy in -1..1) for (dx in -1..1) {
                    val xx = x + dx
                    val yy = y + dy
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
                    val j = yy * w + xx
                    if (!seen[j] && mask.data[j] >= 0.5f) { seen[j] = true; stack[top++] = j }
                }
            }
            if (size >= minSize) for (k in 0 until size) out.data[piece[k]] = 1f
        }
        return out
    }
}

/** Mean and spread of a face's skin colour in L*a*b*, from the parser's skin label. */
internal class SkinModel(private val mean: FloatArray, private val sd: FloatArray, val luma: Double) {

    /** Distance of pixel [i] of a L*a*b* image from the skin colour, in (floored) standard deviations. */
    fun distance(lab: FloatImage, i: Int): Float {
        val p = lab.plane
        var d = 0f
        for (c in 0 until 3) {
            val z = (lab.data[c * p + i] - mean[c]) / sd[c]
            d += z * z
        }
        return sqrt(d)
    }

    companion object {
        fun of(crop: FloatImage, labels: ByteArray): SkinModel? {
            val p = crop.plane
            val lab = ImageOps.rgbToLab(crop)
            val y = ImageOps.luma(crop)
            var n = 0
            val sum = DoubleArray(3)
            val sq = DoubleArray(3)
            var lum = 0.0
            for (i in 0 until p) if (labels[i].toInt() == FaceParser.SKIN) {
                n++
                lum += y.data[i]
                for (c in 0 until 3) { val v = lab.data[c * p + i].toDouble(); sum[c] += v; sq[c] += v * v }
            }
            if (n < 300) return null
            val mean = FloatArray(3) { (sum[it] / n).toFloat() }
            // Floors keep flat, evenly lit skin from making every pixel look foreign.
            val floor = floatArrayOf(4f, 2f, 2f)
            val sd = FloatArray(3) { max(floor[it], sqrt(max(0.0, sq[it] / n - mean[it].toDouble() * mean[it])).toFloat()) }
            return SkinModel(mean, sd, lum / n)
        }
    }
}
