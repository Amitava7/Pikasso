package com.pikasso.core.identity

import com.pikasso.core.composite.FaceParser
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Facial hair: whether a face has a beard and where it is ([analyse], from
 * face parsing), and whether a rendered face keeps the original's beard or
 * lack of one ([cost]).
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

    /**
     * The same, for a face whose own beard was put back over the new one: the
     * beard is the original's by construction, and what is left to differ is
     * mostly the new face's cheeks the comparison is made against.
     */
    const val TOLERANCE_RESTORED = 0.6f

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

    // ---- presence and where it is, from face parsing ----------------------------------------

    /**
     * A parsed face whose [Analysis.score] is above this has a beard or
     * moustache. Set low on purpose: putting back a "beard" a face does not
     * have changes next to nothing (the mask only takes hair-like pixels),
     * while missing one loses it.
     */
    const val PRESENT = 1.0f

    /** A score above this is an unmistakable beard (enough to settle an unsure gender call). */
    const val STRONG = 2.0f

    /**
     * Facial hair in a face's work space. [score] compares the moustache and
     * chin with the cheeks (texture, darkness, colour unlike the skin); [mask]
     * is soft, 1 on skin-labelled pixels of the moustache, chin and jaw that
     * look like hair. Parsing labels a thick beard partly as hair, which the
     * paste mask never covers; the stubble and short beard it labels as skin
     * are what a swap would paint over, and what [mask] gives back.
     */
    class Analysis(val score: Float, val mask: FloatImage) {
        val present: Boolean get() = score > PRESENT
    }

    /**
     * [crop] is the original face in its work space (RGB 0..255), [labels]
     * the parser's classes for it, [keypoints] the five landmarks in crop
     * pixels. Null when the face shows too little cheek or chin to judge.
     */
    fun analyse(crop: FloatImage, labels: ByteArray, keypoints: FloatArray): Analysis? {
        val w = crop.width
        val h = crop.height
        val p = w * h
        val s = w / 512f
        val eyeY = (keypoints[1] + keypoints[3]) / 2f
        val noseX = keypoints[4]
        val noseY = keypoints[5]
        val mouthY = (keypoints[7] + keypoints[9]) / 2f
        var iod = hypot(keypoints[2] - keypoints[0], keypoints[3] - keypoints[1])
        var ml = min(keypoints[6], keypoints[8])
        var mr = max(keypoints[6], keypoints[8])
        var fh = mouthY - eyeY
        if (iod < 0.12f * w || fh < 0.08f * h) {
            // Profile: the keypoints bunch up; size the zones from the crop instead.
            iod = 0.25f * w
            fh = max(fh, 0.2f * h)
            val c = (ml + mr) / 2f
            ml = c - 0.09f * w
            mr = c + 0.09f * w
        }
        val mw = max(mr - ml, 0.3f * iod)
        val lipsRaw = FloatImage(w, h, 1)
        var ulTop = Float.MAX_VALUE
        var llBottom = -1f
        var ulN = 0
        var llN = 0
        for (i in 0 until p) {
            val l = labels[i].toInt()
            if (l == FaceParser.MOUTH || l == FaceParser.U_LIP || l == FaceParser.L_LIP) lipsRaw.data[i] = 1f
            val x = i % w
            if (x <= ml || x >= mr) continue
            val y = (i / w).toFloat()
            if (l == FaceParser.U_LIP) { ulN++; if (y < ulTop) ulTop = y }
            if (l == FaceParser.L_LIP) { llN++; if (y > llBottom) llBottom = y }
        }
        if (ulN < 20) ulTop = mouthY - 0.12f * fh
        if (llN < 20) llBottom = mouthY + 0.12f * fh
        val lips = ImageOps.dilate(lipsRaw, max(1, (2 * s).roundToInt()))

        val lab = ImageOps.rgbToLab(crop)
        val y = ImageOps.luma(crop)
        val blur = ImageOps.gaussianBlur(y, 1.5f * s)
        val hp2 = FloatImage(w, h, 1, FloatArray(p) { val d = y.data[it] - blur.data[it]; d * d })
        val texImg = ImageOps.gaussianBlur(hp2, 3f * s)
        for (i in 0 until p) texImg.data[i] = sqrt(max(0f, texImg.data[i]))

        // Reference: cheek skin between the eyes and the nose tip, clear of the nose.
        val moustacheTop = noseY + 0.25f * (mouthY - noseY)
        val refTop = eyeY + 0.35f * (noseY - eyeY)
        val refBottom = noseY + 0.1f * (mouthY - noseY)
        var refN = 0
        val refSum = DoubleArray(3)
        val refSq = DoubleArray(3)
        var refTex = 0.0
        for (i in 0 until p) {
            if (labels[i].toInt() != FaceParser.SKIN) continue
            val yy = (i / w).toFloat()
            val xx = (i % w).toFloat()
            if (yy <= refTop || yy >= refBottom || abs(xx - noseX) <= 0.3f * iod) continue
            refN++
            refTex += texImg.data[i]
            for (c in 0 until 3) { val v = lab.data[c * p + i].toDouble(); refSum[c] += v; refSq[c] += v * v }
        }
        if (refN < (200 * s * s).roundToInt().coerceAtLeast(30)) return null
        val mean = FloatArray(3) { (refSum[it] / refN).toFloat() }
        val floor = floatArrayOf(4f, 2f, 2f)
        val sd = FloatArray(3) { max(floor[it], sqrt(max(0.0, refSq[it] / refN - mean[it].toDouble() * mean[it])).toFloat()) }
        val rt = max(refTex / refN, 0.3).toFloat()
        val dist = FloatImage(w, h, 1)
        for (i in 0 until p) {
            var d = 0f
            for (c in 0 until 3) { val z = (lab.data[c * p + i] - mean[c]) / sd[c]; d += z * z }
            dist.data[i] = sqrt(d)
        }
        val distS = ImageOps.gaussianBlur(dist, 2f * s)

        var zN = 0
        var zL = 0.0
        var zTex = 0.0
        var zForeign = 0
        val zone = FloatImage(w, h, 1)
        val like = FloatImage(w, h, 1)
        for (i in 0 until p) {
            val l = labels[i].toInt()
            if (lips.data[i] > 0.5f) continue
            val skinOrHair = l == FaceParser.SKIN || l == FaceParser.HAIR
            if (!skinOrHair) continue
            val xx = (i % w).toFloat()
            val yy = (i / w).toFloat()
            val moustache = yy > moustacheTop && yy < ulTop && xx > ml - 0.1f * mw && xx < mr + 0.1f * mw
            val chin = yy > llBottom + 0.03f * fh && yy < mouthY + 0.75f * fh && xx > ml - 0.25f * mw && xx < mr + 0.25f * mw
            val jaw = yy > noseY + 0.2f * (mouthY - noseY) && yy < mouthY + 0.9f * fh && l == FaceParser.SKIN
            if (moustache || chin) {
                zN++
                zL += lab.data[i]
                zTex += texImg.data[i]
                if (distS.data[i] > 2.5f) zForeign++
            }
            if (moustache || chin || jaw) {
                zone.data[i] = 1f
                val a = ((distS.data[i] - 2f) / 2f).coerceIn(0f, 1f) * 0.6f
                val b = ((texImg.data[i] / rt - 1.3f) / 1.5f).coerceIn(0f, 1f) * 0.6f
                like.data[i] = min(1f, a + b)
            }
        }
        if (zN < (200 * s * s).roundToInt().coerceAtLeast(30)) return null
        val texture = ln(max(zTex / zN, 0.3) / rt).toFloat()
        val dark = ((mean[0] - zL / zN) / max(mean[0].toDouble(), 1.0)).toFloat()
        val foreign = zForeign.toFloat() / zN
        val score = texture + 2f * dark + 2f * foreign

        // Beard-like pixels, gaps between strands closed, specks opened away, softened.
        var m = FloatImage(w, h, 1, FloatArray(p) { if (like.data[it] > 0.5f) 1f else 0f })
        val close = max(1, (3 * s).roundToInt())
        val open = max(1, (2 * s).roundToInt())
        m = ImageOps.erode(ImageOps.dilate(m, close), close)
        m = ImageOps.dilate(ImageOps.erode(m, open), open)
        for (i in 0 until p) if (zone.data[i] < 0.5f || labels[i].toInt() != FaceParser.SKIN) m.data[i] = 0f
        val soft = ImageOps.gaussianBlur(m, 3f * s)
        for (i in 0 until p) soft.data[i] = soft.data[i].coerceIn(0f, 1f)
        return Analysis(score, soft)
    }
}
