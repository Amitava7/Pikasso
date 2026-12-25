package com.pikasso.core.composite

import com.pikasso.core.geometry.Affine
import com.pikasso.core.identity.Prng
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.Interp
import com.pikasso.core.image.PixelImage
import com.pikasso.core.image.readRegion
import com.pikasso.core.image.writeRegion
import com.pikasso.core.render.WorkSpace
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class LayerKind { RENDERED, BLURRED }

/** One finished face: colour and alpha in its work space, ready to paint into the photo. */
class FaceLayer(
    val space: WorkSpace,
    val rgb: FloatImage,
    val alpha: FloatImage,
    val kind: LayerKind,
    val seed: Long,
    /** Painting order: smaller faces first so nearer (bigger) faces end up on top. */
    val order: Float,
    /** For [LayerKind.BLURRED]: Gaussian sigma in work-space pixels, applied to the photo as painted. */
    val blurSigma: Float = 0f,
    /** Skin to grow over the smooth new face at the photo's own resolution. */
    val texture: Texture? = null,
) {
    /** The regions are found on first use, so candidates that are never painted cost nothing. */
    class Texture(val strength: Float, val seed: Long, regions: () -> SkinTexture.Regions?) {
        val regions by lazy(regions)
    }

    /** Photo rectangle the layer can touch. */
    fun bounds(imageW: Int, imageH: Int): IntRect {
        var minX = Int.MAX_VALUE; var minY = Int.MAX_VALUE; var maxX = Int.MIN_VALUE; var maxY = Int.MIN_VALUE
        val w = alpha.width
        for (y in 0 until alpha.height) for (x in 0 until w) {
            if (alpha.data[y * w + x] > 1e-3f) {
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
        }
        if (minX > maxX) return IntRect(0, 0, 0, 0)
        val inv = space.toImage
        val xs = DoubleArray(4); val ys = DoubleArray(4)
        listOf(minX to minY, maxX + 1 to minY, minX to maxY + 1, maxX + 1 to maxY + 1).forEachIndexed { i, (x, y) ->
            xs[i] = inv.mapX(x.toDouble(), y.toDouble()); ys[i] = inv.mapY(x.toDouble(), y.toDouble())
        }
        return IntRect(
            floor(xs.min()).toInt() - 2, floor(ys.min()).toInt() - 2,
            ceil(xs.max()).toInt() + 3, ceil(ys.max()).toInt() + 3,
        ).intersect(IntRect(0, 0, imageW, imageH))
    }
}

/** Colour matching, grain and painting faces back into the photo at full resolution. */
object Compositor {

    /**
     * Moves the rendered face's colour statistics toward the original's in
     * CIE L*a*b*, measured over the original's skin. [strength] 0..1 is the
     * "skin-tone match" slider. Contrast changes are clamped so a badly lit
     * region cannot blow the result out.
     */
    fun colourMatch(rendered: FloatImage, original: FloatImage, skin: FloatImage, strength: Float): FloatImage {
        if (strength <= 0f) return rendered
        val p = rendered.plane
        var n = 0
        for (i in 0 until p) if (skin.data[i] > 0.5f) n++
        if (n < 200) return rendered
        val ro = ImageOps.rgbToLab(original)
        val rr = ImageOps.rgbToLab(rendered)
        for (c in 0 until 3) {
            var mo = 0.0; var mr = 0.0
            for (i in 0 until p) if (skin.data[i] > 0.5f) { mo += ro.data[c * p + i]; mr += rr.data[c * p + i] }
            mo /= n; mr /= n
            var vo = 0.0; var vr = 0.0
            for (i in 0 until p) if (skin.data[i] > 0.5f) {
                val a = ro.data[c * p + i] - mo; vo += a * a
                val b = rr.data[c * p + i] - mr; vr += b * b
            }
            val so = sqrt(vo / n)
            val sr = sqrt(vr / n)
            val ratio = if (sr > 1e-3) (so / sr).coerceIn(0.75, 1.33) else 1.0
            for (i in 0 until p) {
                val v = rr.data[c * p + i]
                val matched = ((v - mr) * ratio + mo).toFloat()
                rr.data[c * p + i] = v + (matched - v) * strength
            }
        }
        return ImageOps.labToRgb(rr)
    }

    /**
     * Paints [layers] over [output] (which starts as a copy of [original]).
     * Only each face's own rectangle is read and written. Grain matching adds
     * noise so the new face carries the same sensor noise as the photo around
     * it, scaled by [grain] (0..1). Faces the photo shows softer than the
     * rendered result are blurred to the same softness first.
     */
    fun paint(original: PixelImage, output: PixelImage, layers: List<FaceLayer>, grain: Float) {
        val sorted = layers.sortedBy { it.order }
        for (layer in sorted) {
            if (layer.kind != LayerKind.RENDERED) continue
            val rect = layer.bounds(output.width, output.height)
            if (rect.isEmpty) continue
            paintLayer(original, output, layer, rect, grain)
        }
        // Blurs go last and blur the photo as painted so far, so a blur that
        // overlaps a neighbour can never bring back that neighbour's original
        // face. Rendered faces are kept out of blurs altogether: they are
        // already anonymous, and smearing one would only leave a visible seam.
        val rendered = sorted.filter { it.kind == LayerKind.RENDERED }
        for (layer in sorted) {
            if (layer.kind != LayerKind.BLURRED) continue
            val rect = layer.bounds(output.width, output.height)
            if (rect.isEmpty) continue
            paintBlur(original, output, layer, rect, grain, rendered)
        }
    }

    /** [layer]'s alpha resampled into the photo rectangle [rect]. */
    private fun alphaIn(layer: FaceLayer, rect: IntRect): FloatImage {
        val regionToLayer = layer.space.toWork.after(Affine.translate(rect.x.toDouble(), rect.y.toDouble()))
        return ImageOps.warpAffine(layer.alpha, regionToLayer.inverse(), rect.width, rect.height, Border.CONSTANT, 0f)
    }

    private fun paintBlur(
        original: PixelImage, output: PixelImage, layer: FaceLayer, rect: IntRect, grain: Float, keepOut: List<FaceLayer>,
    ) {
        val sigma = (layer.blurSigma / layer.space.toWork.scale).toFloat().coerceAtLeast(0.5f)
        val pad = ceil(3f * sigma).toInt()
        val outer = IntRect(rect.x - pad, rect.y - pad, rect.x2 + pad, rect.y2 + pad).intersect(IntRect(0, 0, output.width, output.height))
        val blurredOuter = ImageOps.gaussianBlur(output.readRegion(outer), sigma)
        val face = FloatImage(rect.width, rect.height, 3)
        val dx = rect.x - outer.x
        val dy = rect.y - outer.y
        for (c in 0 until 3) for (y in 0 until rect.height) {
            System.arraycopy(blurredOuter.data, c * blurredOuter.plane + (y + dy) * outer.width + dx, face.data, c * face.plane + y * rect.width, rect.width)
        }
        val a = alphaIn(layer, rect)
        for (n in keepOut) {
            if (n.bounds(output.width, output.height).intersect(rect).isEmpty) continue
            val na = alphaIn(n, rect)
            for (i in a.data.indices) a.data[i] *= 1f - na.data[i].coerceIn(0f, 1f)
        }
        val orig = original.readRegion(rect)
        val cur = output.readRegion(rect)
        val core = FloatImage(rect.width, rect.height, 1)
        for (i in a.data.indices) core.data[i] = if (a.data[i] > 0.6f) 1f else 0f
        if (grain > 0f && core.data.count { it > 0f } > 64) addGrain(face, orig, core, grain, layer.seed)
        val p = face.plane
        for (c in 0 until 3) {
            val o = c * p
            for (i in 0 until p) {
                val m = a.data[i]
                if (m <= 0f) continue
                cur.data[o + i] = cur.data[o + i] * (1f - m) + face.data[o + i] * m
            }
        }
        output.writeRegion(cur, rect.x, rect.y)
    }

    private fun paintLayer(original: PixelImage, output: PixelImage, layer: FaceLayer, rect: IntRect, grain: Float) {
        // Work pixels per photo pixel; shrink the layer first when it is much bigger than the face in the photo.
        val workPerImage = layer.space.toWork.scale
        val k = if (workPerImage >= 2.0) floor(workPerImage).toInt() else 1
        var rgb = layer.rgb
        var alpha = layer.alpha
        var toWork = layer.space.toWork
        if (k > 1) {
            rgb = ImageOps.downsampleBox(rgb, k)
            alpha = ImageOps.downsampleBox(alpha, k)
            toWork = Affine(1.0 / k, 0.0, -(k - 1) / (2.0 * k), 0.0, 1.0 / k, -(k - 1) / (2.0 * k)).after(toWork)
        }
        // Region-local transform: region pixel -> layer pixel.
        val regionToLayer = toWork.after(Affine.translate(rect.x.toDouble(), rect.y.toDouble()))
        val layerToRegion = regionToLayer.inverse()
        val face = ImageOps.warpAffine(rgb, layerToRegion, rect.width, rect.height, Border.REPLICATE, 0f, Interp.BICUBIC)
        val a = ImageOps.warpAffine(alpha, layerToRegion, rect.width, rect.height, Border.CONSTANT, 0f)
        face.clamp(0f, 255f)
        val orig = original.readRegion(rect)
        val cur = if (output === original) orig.copy() else output.readRegion(rect)

        val core = FloatImage(rect.width, rect.height, 1)
        for (i in a.data.indices) core.data[i] = if (a.data[i] > 0.6f) 1f else 0f
        val coreCount = core.data.count { it > 0f }
        if (coreCount > 64) {
            if (layer.kind == LayerKind.RENDERED) matchSoftness(face, orig, core)
            val texture = layer.texture
            val regions = texture?.regions
            if (regions != null) {
                val toLayer = layer.space.toWork.after(Affine.translate(rect.x.toDouble(), rect.y.toDouble()))
                val toRegion = toLayer.inverse()
                val skin = ImageOps.warpAffine(regions.skin, toRegion, rect.width, rect.height, Border.CONSTANT, 0f)
                val lips = ImageOps.warpAffine(regions.lips, toRegion, rect.width, rect.height, Border.CONSTANT, 0f)
                SkinTexture.grow(face, orig, skin, lips, toLayer, layer.space.size, texture.strength, texture.seed)
            }
            if (grain > 0f) addGrain(face, orig, core, grain, layer.seed)
        }
        val p = face.plane
        for (c in 0 until 3) {
            val o = c * p
            for (i in 0 until p) {
                val m = a.data[i]
                if (m <= 0f) continue
                cur.data[o + i] = cur.data[o + i] * (1f - m) + face.data[o + i] * m
            }
        }
        output.writeRegion(cur, rect.x, rect.y)
    }

    /**
     * Band-pass energy (difference of Gaussians) inside the core mask: a
     * sharpness measure that sensor noise does not dominate.
     */
    private fun bandEnergy(img: FloatImage, core: FloatImage): Double {
        val y = ImageOps.luma(img)
        val b1 = ImageOps.gaussianBlur(y, 1.0f)
        val b2 = ImageOps.gaussianBlur(y, 2.0f)
        var s = 0.0; var n = 0
        for (i in y.data.indices) if (core.data[i] > 0f) {
            val d = (b1.data[i] - b2.data[i]).toDouble(); s += d * d; n++
        }
        return if (n == 0) 0.0 else s / n
    }

    private fun matchSoftness(face: FloatImage, orig: FloatImage, core: FloatImage) {
        val target = bandEnergy(orig, core)
        val current = bandEnergy(face, core)
        if (current <= target * 1.3 || target <= 0.0) return
        var best = face
        var bestDiff = abs(current - target)
        for (sigma in floatArrayOf(0.5f, 0.8f, 1.2f, 1.7f, 2.4f, 3.2f)) {
            val b = ImageOps.gaussianBlur(face, sigma)
            val e = bandEnergy(b, core)
            val d = abs(e - target)
            if (d < bestDiff) { best = b; bestDiff = d }
            if (e < target) break
        }
        com.pikasso.core.Diagnostics.log { "softened the new face to match the photo (detail %.2f, photo %.2f)".format(current, target) }
        if (best !== face) System.arraycopy(best.data, 0, face.data, 0, face.data.size)
    }

    /**
     * Robust noise level: MAD of the luma high-pass inside the core mask, in
     * high-pass units (the same units the added grain is calibrated in).
     */
    internal fun noiseSigma(img: FloatImage, core: FloatImage): Float {
        val y = ImageOps.luma(img)
        val b = ImageOps.gaussianBlur(y, 1.0f)
        val vals = ArrayList<Float>()
        for (i in y.data.indices) if (core.data[i] > 0f) vals += y.data[i] - b.data[i]
        if (vals.size < 32) return 0f
        vals.sort()
        val med = vals[vals.size / 2]
        val dev = FloatArray(vals.size) { abs(vals[it] - med) }
        dev.sort()
        return 1.4826f * dev[dev.size / 2]
    }

    private fun addGrain(face: FloatImage, orig: FloatImage, core: FloatImage, strength: Float, seed: Long) {
        val so = noiseSigma(orig, core)
        val sf = noiseSigma(face, core)
        val add = sqrt(max(0f, so * so - sf * sf)) * strength
        if (add < 0.25f) return
        val w = face.width
        val h = face.height
        val rng = Prng(seed)
        // Luma-dominant noise with a little colour, softened slightly like real sensor noise.
        val nl = FloatImage(w, h, 1, FloatArray(w * h) { rng.nextGaussian().toFloat() })
        val nc = FloatImage(w, h, 2, FloatArray(w * h * 2) { rng.nextGaussian().toFloat() })
        val l = ImageOps.gaussianBlur(nl, GRAIN_BLUR)
        val c = ImageOps.gaussianBlur(nc, GRAIN_BLUR * 1.5f)
        // Gains so the added noise's own high-pass std equals the measured deficit.
        val lGain = add / GRAIN_HP_GAIN
        val cGain = add * 0.15f / CHROMA_HP_GAIN
        val p = face.plane
        for (i in 0 until p) {
            val n = l.data[i] * lGain
            val cr = c.data[i] * cGain
            val cb = c.data[p + i] * cGain
            face.data[i] = (face.data[i] + n + cr).coerceIn(0f, 255f)
            face.data[p + i] = (face.data[p + i] + n - 0.5f * (cr + cb)).coerceIn(0f, 255f)
            face.data[2 * p + i] = (face.data[2 * p + i] + n + cb).coerceIn(0f, 255f)
        }
    }

    // Calibration: for unit white noise w, the std of highpass(blur_s(w)) where
    // highpass(x) = x - blur_1(x), as measured with this file's Gaussian kernels
    // (checked in CompositorTest).
    internal const val GRAIN_BLUR = 0.6f
    internal const val GRAIN_HP_GAIN = 0.3393f // blur 0.6
    internal const val CHROMA_HP_GAIN = 0.1443f // blur 0.9

    /** A strong, natural-looking blur over the whole face, for faces that could not be anonymised. */
    fun blurLayer(original: FloatImage, space: WorkSpace, seed: Long, order: Float): FaceLayer {
        val n = original.width
        val faceSize = n / 1.5f
        val sigma = faceSize / 7f
        val blurred = ImageOps.gaussianBlur(original, sigma)
        val alpha = FloatImage(n, n, 1)
        val cx = n / 2f
        val cy = n / 2f
        val rx = faceSize * 0.62f
        val ry = faceSize * 0.74f
        for (y in 0 until n) for (x in 0 until n) {
            val dx = (x - cx) / rx
            val dy = (y - cy) / ry
            alpha.data[y * n + x] = if (dx * dx + dy * dy <= 1f) 1f else 0f
        }
        val soft = ImageOps.gaussianBlur(alpha, faceSize / 20f)
        return FaceLayer(space, blurred, soft, LayerKind.BLURRED, seed, order, blurSigma = sigma)
    }

    fun min3(a: Float, b: Float, c: Float) = min(a, min(b, c))
}
