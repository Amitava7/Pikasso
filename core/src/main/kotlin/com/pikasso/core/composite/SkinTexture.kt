package com.pikasso.core.composite

import com.pikasso.core.geometry.Affine
import com.pikasso.core.identity.Prng
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Human skin for the new face. Swappers and restorers leave skin smooth as
 * plastic, so ordinary skin is grown over it: pores (deeper around the nose)
 * and fine relief shaded by the photo's light, uneven pigment, and creases on
 * the lips. It is made
 * up, not copied: none of the original person's marks or moles come along.
 *
 * Sizes are in millimetres on the face, so pores are right on a close-up and
 * vanish on a distant face. How strong each scale of texture is comes from the
 * photo: just its amount of detail is measured on the original skin, so a sharp
 * photo gets crisp skin and a soft one stays soft.
 */
object SkinTexture {

    /** Where the new face has skin and lips (0..1, in the layer's work space). */
    class Regions(val skin: FloatImage, val lips: FloatImage)

    fun regions(labels: ByteArray, size: Int): Regions {
        val skin = FloatImage(size, size, 1)
        val lips = FloatImage(size, size, 1)
        for (i in 0 until size * size) when (labels[i].toInt()) {
            FaceParser.SKIN, FaceParser.NOSE -> skin.data[i] = 1f
            // Skin shows between brow hairs.
            FaceParser.L_BROW, FaceParser.R_BROW -> skin.data[i] = 0.5f
            FaceParser.U_LIP, FaceParser.L_LIP -> lips.data[i] = 1f
        }
        // Barely feathered: smooth rims around brows, nostrils and lips are what looks airbrushed.
        val s = 1.2f * size / 512f
        return Regions(ImageOps.gaussianBlur(skin, s), ImageOps.gaussianBlur(lips, s))
    }

    /**
     * Grows skin on [face], a photo-resolution crop. [skin] and [lips] are the
     * regions in the crop, [toWork] maps crop pixels to an aligned work space
     * of [workSize], and [original] is the same crop of the photo.
     */
    fun grow(
        face: FloatImage, original: FloatImage, skin: FloatImage, lips: FloatImage,
        toWork: Affine, workSize: Int, strength: Float, seed: Long,
    ) {
        if (strength <= 0f) return
        val w = face.width
        val h = face.height
        val p = face.plane
        val mm = (WORK_PX_PER_MM * workSize / 512.0 / toWork.scale).toFloat() // photo pixels per millimetre
        if (mm < 0.35f) return
        val rng = Prng(seed xor 0x736b696eL)

        // On a close-up each full-size plane is tens of megabytes: as few as possible live at once.
        val midSigma = max(1.2f, 0.45f * mm)
        val coarseSigma = max(2.4f, 1.5f * mm)
        val (gFine, gMid) = gains(original, face, skin, midSigma, coarseSigma)
        val (lx, ly) = light(original, skin)
        val fine = relief(w, h, mm, toWork, workSize, lx, ly, rng)
        val mid = Band(w, h, midSigma, coarseSigma, rng)
        val tone = Band(w, h, coarseSigma, 2.5f * coarseSigma, rng)
        val flush = Band(w, h, 1.3f * coarseSigma, 3f * coarseSigma, rng)

        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            val s = skin.data[i] * strength
            val l = lips.data[i] * strength
            if (s < 0.004f && l < 0.004f) continue
            var r = s * (gFine * fine.data[i] + gMid * mid.at(x, y))
            var g = r
            var b = r
            // Melanin darkens blue most and red least; blood takes mostly green.
            val melanin = s * NATURAL_TONE * tone.at(x, y)
            val blood = s * NATURAL_FLUSH * flush.at(x, y)
            r += 0.75f * melanin + 0.2f * blood
            g += melanin + blood
            b += 1.2f * melanin + 0.8f * blood
            if (l >= 0.004f) {
                val u = (toWork.mapX(x.toDouble(), y.toDouble()) / (WORK_PX_PER_MM * workSize / 512.0)).toFloat()
                val v = (toWork.mapY(x.toDouble(), y.toDouble()) / (WORK_PX_PER_MM * workSize / 512.0)).toFloat()
                // Creases run across the lips, a little over a millimetre apart, and wander.
                val bend = 0.5f * valueNoise(u / 4f, v / 3f, seed + 1)
                val crease = 0.65f * valueNoise((u + bend) / 0.75f, v / 5f, seed + 2) + 0.35f * valueNoise((u + bend) / 0.4f, v / 3f, seed + 3)
                val d = l * ((gFine + gMid) * LIP_CREASE * crease + 0.5f * gFine * fine.data[i])
                r += d; g += d; b += d
            }
            face.data[i] = shade(face.data[i], r)
            face.data[p + i] = shade(face.data[p + i], g)
            face.data[2 * p + i] = shade(face.data[2 * p + i], b)
        }
    }

    private fun shade(v: Float, d: Float) = ((v + OFFSET) * exp(d.coerceIn(-0.35f, 0.3f)) - OFFSET).coerceIn(0f, 255f)

    /**
     * The finest scale: skin as a surface, lit from ([lx], [ly]). Shallow
     * dents (pores) in fine, irregular bumps; what the camera sees of them is
     * mostly their lit and shaded sides, not dark dots.
     */
    private fun relief(w: Int, h: Int, mm: Float, toWork: Affine, workSize: Int, lx: Float, ly: Float, rng: Prng): FloatImage {
        val p = w * h
        val height = Band(w, h, max(0.6f, 0.16f * mm), max(1.3f, 0.6f * mm), rng).full(w, h)
        if (mm >= 1f) {
            val dents = pores(w, h, mm, toWork, workSize, rng)
            for (i in 0 until p) height.data[i] = 0.6f * height.data[i] + dents.data[i]
        }
        val out = FloatImage(w, h, 1)
        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            val gx = height.data[if (x < w - 1) i + 1 else i] - height.data[if (x > 0) i - 1 else i]
            val gy = height.data[if (y < h - 1) i + w else i] - height.data[if (y > 0) i - w else i]
            out.data[i] = -(gx * lx + gy * ly)
        }
        normalise(out)
        normalise(height)
        // Sides catch the light, dents hold a little shade; no single dot stands out.
        for (i in 0 until p) out.data[i] = tanh((0.8f * out.data[i] + 0.45f * height.data[i]) / 2.2f)
        normalise(out)
        return out
    }

    /** Which way the light falls across the skin in the photo, as a unit vector pointing to it. */
    private fun light(original: FloatImage, skin: FloatImage): Pair<Float, Float> {
        val y = ImageOps.luma(original)
        val w = original.width
        var n = 0.0; var sx = 0.0; var sy = 0.0; var sv = 0.0
        for (i in y.data.indices) if (skin.data[i] > 0.9f) { n++; sx += i % w; sy += i / w; sv += y.data[i] }
        if (n < 200) return 0f to -1f
        var cx = 0.0; var cy = 0.0
        for (i in y.data.indices) if (skin.data[i] > 0.9f) {
            val d = y.data[i] - sv / n
            cx += (i % w - sx / n) * d; cy += (i / w - sy / n) * d
        }
        // Light nearly always comes from above to some degree; an even face counts as lit from there.
        val norm = sqrt(cx * cx + cy * cy).coerceAtLeast(1e-6)
        val x = 0.8 * cx / norm
        val v = 0.8 * cy / norm - 0.6
        val k = sqrt(x * x + v * v).coerceAtLeast(1e-3)
        return (x / k).toFloat() to (v / k).toFloat()
    }

    /** Dents on a jittered grid, wider and deeper toward the nose, as heights below zero. */
    private fun pores(w: Int, h: Int, mm: Float, toWork: Affine, workSize: Int, rng: Prng): FloatImage {
        val out = FloatImage(w, h, 1)
        val pitch = 0.95f * mm
        val cols = ceil(w / pitch).toInt()
        val rows = ceil(h / pitch).toInt()
        val noseX = 0.5 * workSize
        val noseY = 0.61 * workSize
        val spread = 32.0 * WORK_PX_PER_MM * workSize / 512.0
        for (r in 0 until rows) for (c in 0 until cols) {
            val x = (c + 0.5f + 0.9f * (rng.nextDouble().toFloat() - 0.5f) + if (r % 2 == 0) 0.25f else -0.25f) * pitch
            val y = (r + 0.5f + 0.9f * (rng.nextDouble().toFloat() - 0.5f)) * pitch
            val size = rng.nextDouble().toFloat()
            val deep = rng.nextDouble().toFloat()
            val dx = (toWork.mapX(x.toDouble(), y.toDouble()) - noseX) / spread
            val dy = (toWork.mapY(x.toDouble(), y.toDouble()) - noseY) / spread
            val centre = exp(-(dx * dx + dy * dy)).toFloat()
            val radius = (0.13f + 0.12f * size * size + 0.05f * centre) * mm
            // Dots finer than the photo's pixels fade instead of aliasing.
            val sigma = sqrt(radius * radius + 0.25f)
            val depth = -(0.4f + 1.6f * deep) * (0.45f + 0.9f * centre) * radius * radius / (sigma * sigma)
            val reach = ceil(2.6f * sigma).toInt()
            val k = 1f / (2f * sigma * sigma)
            val x0 = floor(x).toInt()
            val y0 = floor(y).toInt()
            for (yy in max(0, y0 - reach)..min(h - 1, y0 + reach)) for (xx in max(0, x0 - reach)..min(w - 1, x0 + reach)) {
                val ex = xx - x
                val ey = yy - y
                out.data[yy * w + xx] += depth * exp(-(ex * ex + ey * ey) * k)
            }
        }
        return out
    }

    /** Noise between two scales. Coarse bands hold nothing fine, so they are kept small and sampled. */
    private class Band(w: Int, h: Int, lo: Float, hi: Float, rng: Prng) {
        private val k = max(1, floor(lo / 1.5f).toInt())
        private val img: FloatImage

        init {
            val sw = w / k + 2
            val sh = h / k + 2
            val white = FloatImage(sw, sh, 1, FloatArray(sw * sh) { rng.nextGaussian().toFloat() })
            img = ImageOps.gaussianBlur(white, lo / k)
            val b = ImageOps.gaussianBlur(white, hi / k)
            for (i in img.data.indices) img.data[i] -= b.data[i]
            normalise(img)
        }

        fun at(x: Int, y: Int): Float {
            val sw = img.width
            if (k == 1) return img.data[y * sw + x]
            val fx = (x % k).toFloat() / k
            val fy = (y % k).toFloat() / k
            val i = y / k * sw + x / k
            val d = img.data
            return (d[i] + (d[i + 1] - d[i]) * fx) * (1f - fy) + (d[i + sw] + (d[i + sw + 1] - d[i + sw]) * fx) * fy
        }

        fun full(w: Int, h: Int) = FloatImage(w, h, 1, FloatArray(w * h) { at(it % w, it / w) })
    }

    private fun normalise(img: FloatImage) {
        var s = 0.0
        for (v in img.data) s += v.toDouble() * v
        val k = (1.0 / sqrt(s / img.data.size).coerceAtLeast(1e-9)).toFloat()
        for (i in img.data.indices) img.data[i] *= k
    }

    /**
     * How strongly to add the fine and middle scales so the new skin has as
     * much of each as the photo's, kept near what skin naturally shows.
     * Medians, so single marks and edges do not count.
     */
    private fun gains(original: FloatImage, face: FloatImage, skin: FloatImage, mid: Float, coarse: Float): Pair<Float, Float> {
        val o = logLuma(original)
        val wantFine = level(o, skin, 0f, mid)
        val wantMid = level(o, skin, mid, coarse)
        if (wantFine < 0f) return NATURAL_FINE to NATURAL_MID
        val f = logLuma(face)
        val haveFine = level(f, skin, 0f, mid)
        val haveMid = level(f, skin, mid, coarse)
        return (CRISP * missing(wantFine, haveFine)).coerceIn(0.5f * NATURAL_FINE, 2f * NATURAL_FINE) to
            missing(wantMid, haveMid).coerceIn(0.5f * NATURAL_MID, 1.2f * NATURAL_MID)
    }

    private fun missing(want: Float, have: Float) = sqrt(max(0f, want * want - have * have))

    private fun level(img: FloatImage, skin: FloatImage, lo: Float, hi: Float): Float {
        val a = if (lo > 0f) ImageOps.gaussianBlur(img, lo) else img
        val b = ImageOps.gaussianBlur(img, hi)
        val n = skin.data.count { it > 0.9f }
        if (n < 200) return -1f
        val step = max(1, n / 40_000)
        val v = FloatArray(n / step + 1)
        var seen = 0
        var k = 0
        for (i in skin.data.indices) if (skin.data[i] > 0.9f) { if (seen++ % step == 0 && k < v.size) v[k++] = abs(a.data[i] - b.data[i]) }
        v.sort(0, k)
        return 1.4826f * v[k / 2]
    }

    private fun logLuma(img: FloatImage): FloatImage {
        val y = ImageOps.luma(img)
        for (i in y.data.indices) y.data[i] = ln(max(0f, y.data[i]) + OFFSET)
        return y
    }

    /** Smooth random values in about -1..1, one per unit cell. */
    private fun valueNoise(x: Float, y: Float, seed: Long): Float {
        val xi = floor(x).toInt()
        val yi = floor(y).toInt()
        val fx = ease(x - xi)
        val fy = ease(y - yi)
        val a = hash(xi, yi, seed); val b = hash(xi + 1, yi, seed)
        val c = hash(xi, yi + 1, seed); val d = hash(xi + 1, yi + 1, seed)
        return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy
    }

    private fun ease(t: Float) = t * t * (3f - 2f * t)

    private fun hash(x: Int, y: Int, seed: Long): Float {
        var z = seed * 31 + x * 0x1f123bb5L + y * 0x5f356495L
        z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L
        z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L
        return ((z ushr 40).toInt() and 0xffff) / 32767.5f - 1f
    }

    /** FFHQ-aligned faces at 512: the eyes are 126 pixels, about 63 mm, apart. */
    const val WORK_PX_PER_MM = 2.0

    // Typical log contrast of each scale on well-lit skin.
    private const val NATURAL_FINE = 0.030f
    private const val NATURAL_MID = 0.018f
    private const val NATURAL_TONE = 0.018f
    private const val NATURAL_FLUSH = 0.013f
    private const val LIP_CREASE = 1.6f

    /** A touch more than measured: the median misses the photo's strongest texture. */
    private const val CRISP = 1.25f

    /** Keeps ratios sane in deep shadow. */
    private const val OFFSET = 12f
}
