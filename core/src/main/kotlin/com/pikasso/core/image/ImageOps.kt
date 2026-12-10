package com.pikasso.core.image

import com.pikasso.core.geometry.Affine
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class Border { CONSTANT, REPLICATE }

enum class Interp { BILINEAR, BICUBIC }

object ImageOps {

    /**
     * Warps [src] by [m] (source to destination coordinates) into an
     * [outW] x [outH] image. Same conventions as cv2.warpAffine.
     */
    fun warpAffine(
        src: FloatImage,
        m: Affine,
        outW: Int,
        outH: Int,
        border: Border = Border.CONSTANT,
        borderValue: Float = 0f,
        interp: Interp = Interp.BILINEAR,
    ): FloatImage {
        val inv = m.inverse()
        val out = FloatImage(outW, outH, src.channels)
        val sw = src.width
        val sh = src.height
        val sp = src.plane
        val op = out.plane
        val ch = src.channels
        val sd = src.data
        val od = out.data
        for (y in 0 until outH) {
            // Incremental mapping along the row.
            var sx = inv.a * 0 + inv.b * y + inv.c
            var sy = inv.d * 0 + inv.e * y + inv.f
            for (x in 0 until outW) {
                val o = y * outW + x
                if (interp == Interp.BICUBIC) {
                    sampleBicubic(sd, sw, sh, sp, ch, sx, sy, border, borderValue, od, o, op)
                } else {
                    sampleBilinear(sd, sw, sh, sp, ch, sx, sy, border, borderValue, od, o, op)
                }
                sx += inv.a
                sy += inv.d
            }
        }
        return out
    }

    private fun sampleBilinear(
        sd: FloatArray, sw: Int, sh: Int, sp: Int, ch: Int,
        sx: Double, sy: Double, border: Border, bv: Float,
        od: FloatArray, o: Int, op: Int,
    ) {
        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        val fx = (sx - x0).toFloat()
        val fy = (sy - y0).toFloat()
        val inside = x0 >= 0 && y0 >= 0 && x0 + 1 < sw && y0 + 1 < sh
        if (inside) {
            val i00 = y0 * sw + x0
            val w00 = (1 - fx) * (1 - fy)
            val w01 = fx * (1 - fy)
            val w10 = (1 - fx) * fy
            val w11 = fx * fy
            for (c in 0 until ch) {
                val b = c * sp + i00
                od[c * op + o] = sd[b] * w00 + sd[b + 1] * w01 + sd[b + sw] * w10 + sd[b + sw + 1] * w11
            }
            return
        }
        if (border == Border.CONSTANT && (x0 + 1 < 0 || y0 + 1 < 0 || x0 > sw - 1 || y0 > sh - 1)) {
            for (c in 0 until ch) od[c * op + o] = bv
            return
        }
        for (c in 0 until ch) {
            val v00 = px(sd, sw, sh, sp, c, x0, y0, border, bv)
            val v01 = px(sd, sw, sh, sp, c, x0 + 1, y0, border, bv)
            val v10 = px(sd, sw, sh, sp, c, x0, y0 + 1, border, bv)
            val v11 = px(sd, sw, sh, sp, c, x0 + 1, y0 + 1, border, bv)
            od[c * op + o] = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy
        }
    }

    private fun cubicWeights(t: Float, w: FloatArray) {
        val t2 = t * t
        val t3 = t2 * t
        w[0] = (-t3 + 2 * t2 - t) * 0.5f
        w[1] = (3 * t3 - 5 * t2 + 2) * 0.5f
        w[2] = (-3 * t3 + 4 * t2 + t) * 0.5f
        w[3] = (t3 - t2) * 0.5f
    }

    private val cubicTls = ThreadLocal.withInitial { Array(2) { FloatArray(4) } }

    private fun sampleBicubic(
        sd: FloatArray, sw: Int, sh: Int, sp: Int, ch: Int,
        sx: Double, sy: Double, border: Border, bv: Float,
        od: FloatArray, o: Int, op: Int,
    ) {
        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        if (border == Border.CONSTANT && (x0 + 2 < 0 || y0 + 2 < 0 || x0 - 1 > sw - 1 || y0 - 1 > sh - 1)) {
            for (c in 0 until ch) od[c * op + o] = bv
            return
        }
        val ws = cubicTls.get()
        val wx = ws[0]
        val wy = ws[1]
        cubicWeights((sx - x0).toFloat(), wx)
        cubicWeights((sy - y0).toFloat(), wy)
        val inside = x0 - 1 >= 0 && y0 - 1 >= 0 && x0 + 2 < sw && y0 + 2 < sh
        for (c in 0 until ch) {
            var acc = 0f
            if (inside) {
                val base = c * sp
                for (j in 0 until 4) {
                    val row = base + (y0 - 1 + j) * sw + x0 - 1
                    acc += wy[j] * (sd[row] * wx[0] + sd[row + 1] * wx[1] + sd[row + 2] * wx[2] + sd[row + 3] * wx[3])
                }
            } else {
                for (j in 0 until 4) {
                    var r = 0f
                    for (i in 0 until 4) r += wx[i] * px(sd, sw, sh, sp, c, x0 - 1 + i, y0 - 1 + j, border, bv)
                    acc += wy[j] * r
                }
            }
            od[c * op + o] = acc
        }
    }

    private fun px(sd: FloatArray, sw: Int, sh: Int, sp: Int, c: Int, x: Int, y: Int, border: Border, bv: Float): Float {
        if (x in 0 until sw && y in 0 until sh) return sd[c * sp + y * sw + x]
        if (border == Border.CONSTANT) return bv
        val cx = x.coerceIn(0, sw - 1)
        val cy = y.coerceIn(0, sh - 1)
        return sd[c * sp + cy * sw + cx]
    }

    /**
     * Warps straight out of a full-size [PixelImage]: reads only the source
     * rectangle the output needs, and box-filters it first when the warp shrinks
     * by 2x or more so small crops of big photos do not alias.
     *
     * [maxResidualShrink] is how much shrinking is left to the warp itself after
     * the box filter: 1 band-limits fully; 2 keeps some of the fine texture
     * (stubble, wrinkles) that models trained on plain bilinear crops rely on.
     */
    fun warpFromPixels(
        img: PixelImage,
        m: Affine,
        outW: Int,
        outH: Int,
        border: Border = Border.CONSTANT,
        interp: Interp = Interp.BILINEAR,
        maxResidualShrink: Double = 1.0,
    ): FloatImage {
        val inv = m.inverse()
        var minX = Double.MAX_VALUE; var minY = Double.MAX_VALUE
        var maxX = -Double.MAX_VALUE; var maxY = -Double.MAX_VALUE
        for ((cx, cy) in listOf(0.0 to 0.0, outW - 1.0 to 0.0, 0.0 to outH - 1.0, outW - 1.0 to outH - 1.0)) {
            val x = inv.mapX(cx, cy)
            val y = inv.mapY(cx, cy)
            minX = min(minX, x); maxX = max(maxX, x)
            minY = min(minY, y); maxY = max(maxY, y)
        }
        val shrink = 1.0 / sqrt(abs(m.determinant)) // source pixels per output pixel
        val factor = prefilterFactor(shrink, maxResidualShrink)
        val pad = 3 + factor
        val rect = IntRect(
            floor(minX).toInt() - pad, floor(minY).toInt() - pad,
            ceil(maxX).toInt() + pad + 1, ceil(maxY).toInt() + pad + 1,
        ).intersect(IntRect.ofImage(img))
        if (rect.isEmpty) {
            return FloatImage(outW, outH, 3)
        }
        var region = img.readRegion(rect)
        var toRegion = Affine.translate(rect.x.toDouble(), rect.y.toDouble()) // region -> image
        if (factor > 1) {
            region = downsampleBox(region, factor)
            // Downsampled pixel i covers region pixels [i*k, i*k + k), centred at i*k + (k-1)/2.
            toRegion = toRegion.after(Affine(factor.toDouble(), 0.0, (factor - 1) / 2.0, 0.0, factor.toDouble(), (factor - 1) / 2.0))
        }
        val clamped = rect != IntRect(floor(minX).toInt() - pad, floor(minY).toInt() - pad, ceil(maxX).toInt() + pad + 1, ceil(maxY).toInt() + pad + 1)
        // Samples off the image edge follow [border]; inside the image the region always covers them.
        val effectiveBorder = if (clamped) border else Border.REPLICATE
        return warpAffine(region, m.after(toRegion), outW, outH, effectiveBorder, 0f, interp)
    }

    private fun prefilterFactor(shrink: Double, maxResidualShrink: Double): Int {
        val f = floor(shrink / maxResidualShrink.coerceAtLeast(1.0)).toInt()
        return if (f >= 2) f else 1
    }

    /** [warpAffine] with the same box prefiltering as [warpFromPixels], for in-memory images. */
    fun warpShrinking(
        src: FloatImage,
        m: Affine,
        outW: Int,
        outH: Int,
        border: Border = Border.CONSTANT,
        interp: Interp = Interp.BILINEAR,
        maxResidualShrink: Double = 1.0,
    ): FloatImage {
        val factor = prefilterFactor(1.0 / sqrt(abs(m.determinant)), maxResidualShrink)
        if (factor < 2) return warpAffine(src, m, outW, outH, border, 0f, interp)
        val small = downsampleBox(src, factor)
        val smallToSrc = Affine(factor.toDouble(), 0.0, (factor - 1) / 2.0, 0.0, factor.toDouble(), (factor - 1) / 2.0)
        return warpAffine(small, m.after(smallToSrc), outW, outH, border, 0f, interp)
    }

    /** Box-filter downsample by an integer factor; partial edge blocks average what exists. */
    fun downsampleBox(src: FloatImage, factor: Int): FloatImage {
        if (factor <= 1) return src.copy()
        val ow = max(1, (src.width + factor - 1) / factor)
        val oh = max(1, (src.height + factor - 1) / factor)
        val out = FloatImage(ow, oh, src.channels)
        val sp = src.plane
        val op = out.plane
        for (c in 0 until src.channels) {
            for (oy in 0 until oh) {
                val y0 = oy * factor
                val y1 = min(src.height, y0 + factor)
                for (ox in 0 until ow) {
                    val x0 = ox * factor
                    val x1 = min(src.width, x0 + factor)
                    var s = 0f
                    for (y in y0 until y1) {
                        val row = c * sp + y * src.width
                        for (x in x0 until x1) s += src.data[row + x]
                    }
                    out.data[c * op + oy * ow + ox] = s / ((y1 - y0) * (x1 - x0))
                }
            }
        }
        return out
    }

    /**
     * Box-filter downsample of a whole [PixelImage], reading [factor] rows at a
     * time so a 200 MP photo never needs to sit in memory as floats.
     */
    fun downsampleBox(img: PixelImage, factor: Int): FloatImage {
        val f = max(1, factor)
        val ow = max(1, (img.width + f - 1) / f)
        val oh = max(1, (img.height + f - 1) / f)
        val out = FloatImage(ow, oh, 3)
        val op = out.plane
        val rows = IntArray(img.width * f)
        val acc = FloatArray(ow * 3)
        for (oy in 0 until oh) {
            val y0 = oy * f
            val nRows = min(f, img.height - y0)
            img.getPixels(rows, 0, img.width, 0, y0, img.width, nRows)
            acc.fill(0f)
            for (r in 0 until nRows) {
                val base = r * img.width
                for (x in 0 until img.width) {
                    val p = rows[base + x]
                    val ox = x / f
                    acc[ox * 3] += red(p).toFloat()
                    acc[ox * 3 + 1] += green(p).toFloat()
                    acc[ox * 3 + 2] += blue(p).toFloat()
                }
            }
            for (ox in 0 until ow) {
                val cols = min(f, img.width - ox * f)
                val n = (cols * nRows).toFloat()
                out.data[oy * ow + ox] = acc[ox * 3] / n
                out.data[op + oy * ow + ox] = acc[ox * 3 + 1] / n
                out.data[2 * op + oy * ow + ox] = acc[ox * 3 + 2] / n
            }
        }
        return out
    }

    /** Resize with box prefiltering for big reductions and bilinear sampling otherwise. */
    fun resize(src: FloatImage, w: Int, h: Int, interp: Interp = Interp.BILINEAR): FloatImage {
        if (w == src.width && h == src.height) return src.copy()
        var s = src
        var sx = src.width.toDouble() / w
        var sy = src.height.toDouble() / h
        val f = floor(min(sx, sy)).toInt()
        if (f >= 2) {
            s = downsampleBox(src, f)
            sx = s.width.toDouble() / w
            sy = s.height.toDouble() / h
        }
        // Pixel-centre aligned scaling, as cv2.resize does.
        val m = Affine(1 / sx, 0.0, 0.5 / sx - 0.5, 0.0, 1 / sy, 0.5 / sy - 0.5)
        return warpAffine(s, m, w, h, Border.REPLICATE, 0f, interp)
    }

    /** Separable Gaussian blur with replicated borders. Large sigmas run on a downscaled copy. */
    fun gaussianBlur(src: FloatImage, sigma: Float): FloatImage {
        if (sigma <= 0.05f) return src.copy()
        if (sigma > 8f && src.width > 32 && src.height > 32) {
            val f = max(2, (sigma / 4f).toInt())
            val small = downsampleBox(src, f)
            val blurred = gaussianBlurDirect(small, sqrt(max(0.25f, sigma * sigma / (f * f) - 0.25f)))
            return resize(blurred, src.width, src.height)
        }
        return gaussianBlurDirect(src, sigma)
    }

    private fun gaussianKernel(sigma: Float): FloatArray {
        val r = max(1, ceil(sigma * 3f).toInt())
        val k = FloatArray(2 * r + 1)
        var sum = 0f
        for (i in -r..r) {
            val v = exp(-(i * i) / (2f * sigma * sigma))
            k[i + r] = v
            sum += v
        }
        for (i in k.indices) k[i] /= sum
        return k
    }

    private fun gaussianBlurDirect(src: FloatImage, sigma: Float): FloatImage {
        val k = gaussianKernel(sigma)
        val r = k.size / 2
        val w = src.width
        val h = src.height
        val tmp = FloatArray(w * h)
        val out = FloatImage(w, h, src.channels)
        val line = FloatArray(max(w, h) + 2 * r)
        for (c in 0 until src.channels) {
            val o = c * src.plane
            // horizontal
            for (y in 0 until h) {
                val row = o + y * w
                for (i in 0 until w + 2 * r) line[i] = src.data[row + (i - r).coerceIn(0, w - 1)]
                for (x in 0 until w) {
                    var s = 0f
                    for (j in k.indices) s += k[j] * line[x + j]
                    tmp[y * w + x] = s
                }
            }
            // vertical
            for (x in 0 until w) {
                for (i in 0 until h + 2 * r) line[i] = tmp[(i - r).coerceIn(0, h - 1) * w + x]
                for (y in 0 until h) {
                    var s = 0f
                    for (j in k.indices) s += k[j] * line[y + j]
                    out.data[o + y * w + x] = s
                }
            }
        }
        return out
    }

    /** Grey dilation (max filter) of a single-channel mask with a square window. */
    fun dilate(mask: FloatImage, radius: Int): FloatImage = morph(mask, radius, true)

    /** Grey erosion (min filter) of a single-channel mask with a square window. */
    fun erode(mask: FloatImage, radius: Int): FloatImage = morph(mask, radius, false)

    private fun morph(mask: FloatImage, radius: Int, max: Boolean): FloatImage {
        require(mask.channels == 1)
        if (radius <= 0) return mask.copy()
        val w = mask.width
        val h = mask.height
        val tmp = FloatArray(w * h)
        val out = FloatImage(w, h, 1)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var v = if (max) -Float.MAX_VALUE else Float.MAX_VALUE
                for (i in max(0, x - radius)..min(w - 1, x + radius)) {
                    val s = mask.data[y * w + i]
                    v = if (max) max(v, s) else min(v, s)
                }
                tmp[y * w + x] = v
            }
        }
        for (x in 0 until w) {
            for (y in 0 until h) {
                var v = if (max) -Float.MAX_VALUE else Float.MAX_VALUE
                for (j in max(0, y - radius)..min(h - 1, y + radius)) {
                    val s = tmp[j * w + x]
                    v = if (max) max(v, s) else min(v, s)
                }
                out.data[y * w + x] = v
            }
        }
        return out
    }

    // ---- colour -----------------------------------------------------------------

    private fun srgbToLinear(v: Float): Float {
        val c = (v / 255f).coerceIn(0f, 1f)
        return if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)
    }

    private fun linearToSrgb(v: Float): Float {
        val c = v.coerceIn(0f, 1f)
        val s = if (c <= 0.0031308f) c * 12.92f else 1.055f * c.pow(1f / 2.4f) - 0.055f
        return s * 255f
    }

    private const val XN = 0.95047f
    private const val ZN = 1.08883f
    private const val EPS = 216f / 24389f
    private const val KAPPA = 24389f / 27f

    private fun labF(t: Float) = if (t > EPS) Math.cbrt(t.toDouble()).toFloat() else (KAPPA * t + 16f) / 116f
    private fun labFInv(f: Float): Float {
        val f3 = f * f * f
        return if (f3 > EPS) f3 else (116f * f - 16f) / KAPPA
    }

    /** sRGB (0..255) to CIE L*a*b* (D65). */
    fun rgbToLab(src: FloatImage): FloatImage {
        require(src.channels == 3)
        val out = FloatImage(src.width, src.height, 3)
        val p = src.plane
        for (i in 0 until p) {
            val r = srgbToLinear(src.data[i])
            val g = srgbToLinear(src.data[p + i])
            val b = srgbToLinear(src.data[2 * p + i])
            val x = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / XN
            val y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b
            val z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / ZN
            val fx = labF(x)
            val fy = labF(y)
            val fz = labF(z)
            out.data[i] = 116f * fy - 16f
            out.data[p + i] = 500f * (fx - fy)
            out.data[2 * p + i] = 200f * (fy - fz)
        }
        return out
    }

    fun labToRgb(lab: FloatImage): FloatImage {
        require(lab.channels == 3)
        val out = FloatImage(lab.width, lab.height, 3)
        val p = lab.plane
        for (i in 0 until p) {
            val fy = (lab.data[i] + 16f) / 116f
            val fx = fy + lab.data[p + i] / 500f
            val fz = fy - lab.data[2 * p + i] / 200f
            val x = labFInv(fx) * XN
            val y = labFInv(fy)
            val z = labFInv(fz) * ZN
            val r = 3.2404542f * x - 1.5371385f * y - 0.4985314f * z
            val g = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z
            val b = 0.0556434f * x - 0.2040259f * y + 1.0572252f * z
            out.data[i] = linearToSrgb(r)
            out.data[p + i] = linearToSrgb(g)
            out.data[2 * p + i] = linearToSrgb(b)
        }
        return out
    }

    /** Rec. 601 luma of an RGB image, 0..255. */
    fun luma(src: FloatImage): FloatImage {
        val out = FloatImage(src.width, src.height, 1)
        val p = src.plane
        for (i in 0 until p) out.data[i] = 0.299f * src.data[i] + 0.587f * src.data[p + i] + 0.114f * src.data[2 * p + i]
        return out
    }

    /** Rotates a [PixelImage] region-free by a multiple of 90 degrees (clockwise) into a new image. */
    fun rotate90(src: IntArrayImage, quarterTurnsCw: Int): IntArrayImage {
        val q = ((quarterTurnsCw % 4) + 4) % 4
        if (q == 0) return src.copy()
        val w = src.width
        val h = src.height
        val out = if (q == 2) IntArrayImage(w, h) else IntArrayImage(h, w)
        for (y in 0 until h) for (x in 0 until w) {
            val p = src.pixels[y * w + x]
            when (q) {
                1 -> out.pixels[x * h + (h - 1 - y)] = p
                2 -> out.pixels[(h - 1 - y) * w + (w - 1 - x)] = p
                3 -> out.pixels[(w - 1 - x) * h + y] = p
            }
        }
        return out
    }

    fun round(v: Double) = v.roundToInt()
}
