package com.pikasso.core.composite

import com.pikasso.core.geometry.Affine
import com.pikasso.core.identity.Prng
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.IntArrayImage
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.argb
import com.pikasso.core.image.readRegion
import com.pikasso.core.render.WorkSpace
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class CompositorTest {

    private fun noise(w: Int, h: Int, seed: Long) = Prng(seed).let { r -> FloatImage(w, h, 1, FloatArray(w * h) { r.nextGaussian().toFloat() }) }

    private fun std(img: FloatImage, margin: Int): Double {
        var s = 0.0; var s2 = 0.0; var n = 0
        for (y in margin until img.height - margin) for (x in margin until img.width - margin) {
            val v = img[0, x, y].toDouble(); s += v; s2 += v * v; n++
        }
        val m = s / n
        return sqrt(s2 / n - m * m)
    }

    private fun highpass(img: FloatImage): FloatImage {
        val b = ImageOps.gaussianBlur(img, 1.0f)
        return FloatImage(img.width, img.height, 1, FloatArray(img.plane) { img.data[it] - b.data[it] })
    }

    @Test
    fun grainGainsMatchTheBlurKernels() {
        // The constants in Compositor must equal what this file's kernels actually do to white noise.
        val w = noise(512, 512, 1)
        assertEquals(Compositor.GRAIN_HP_GAIN.toDouble(), std(highpass(ImageOps.gaussianBlur(w, Compositor.GRAIN_BLUR)), 8), 0.004)
        assertEquals(Compositor.CHROMA_HP_GAIN.toDouble(), std(highpass(ImageOps.gaussianBlur(w, Compositor.GRAIN_BLUR * 1.5f)), 8), 0.003)
    }

    @Test
    fun noiseSigmaMeasuresSensorNoise() {
        val size = 256
        val core = FloatImage.mask(size, size, 1f)
        for (sigma in listOf(2f, 6f, 12f)) {
            val n = noise(size, size, sigma.toLong())
            val img = FloatImage(size, size, 3)
            for (c in 0 until 3) for (i in 0 until img.plane) img.data[c * img.plane + i] = 128f + sigma * n.data[i]
            // White noise keeps 0.8725 of its std through the high-pass.
            assertEquals(sigma * 0.8725f, Compositor.noiseSigma(img, core), sigma * 0.06f)
        }
    }

    @Test
    fun colourMatchMovesSkinTowardOriginal() {
        val size = 64
        val skin = FloatImage.mask(size, size, 1f)
        val original = FloatImage(size, size, 3)
        val rendered = FloatImage(size, size, 3)
        val r = Prng(3)
        for (i in 0 until original.plane) {
            val t = r.nextGaussian().toFloat() * 8f
            original.data[i] = 190f + t; original.data[original.plane + i] = 140f + t; original.data[2 * original.plane + i] = 120f + t
            rendered.data[i] = 150f + t; rendered.data[rendered.plane + i] = 130f + t; rendered.data[2 * rendered.plane + i] = 140f + t
        }
        val full = Compositor.colourMatch(rendered, original, skin, 1f)
        val lo = ImageOps.rgbToLab(original)
        val lf = ImageOps.rgbToLab(full)
        for (c in 0 until 3) assertEquals(lo.mean(c), lf.mean(c), 0.6, "channel $c")
        // Strength 0 leaves it alone; half strength lands in between.
        assertTrue(Compositor.colourMatch(rendered, original, skin, 0f) === rendered)
        val half = ImageOps.rgbToLab(Compositor.colourMatch(rendered, original, skin, 0.5f))
        val lr = ImageOps.rgbToLab(rendered)
        assertEquals((lo.mean(1) + lr.mean(1)) / 2, half.mean(1), 1.0)
    }

    @Test
    fun paintTouchesOnlyTheFaceRegionAndBlendsSeamlessly() {
        val w = 200; val h = 160
        val photo = IntArrayImage(w, h)
        for (y in 0 until h) for (x in 0 until w) photo.pixels[y * w + x] = argb(100f + x * 0.2f, 90f, 80f + y * 0.2f)
        val output = photo.copy()
        // A 128 work canvas covering photo pixels (60..124, 40..104) at 2x.
        val space = WorkSpace(Affine.scale(2.0).after(Affine.translate(-60.0, -40.0)), 128, aligned = true)
        val rgb = FloatImage(128, 128, 3).fill(200f)
        val alpha = FloatImage.mask(128, 128)
        for (y in 0 until 128) for (x in 0 until 128) {
            val d = sqrt(((x - 64f) * (x - 64f) + (y - 64f) * (y - 64f)).toDouble()).toFloat()
            alpha.data[y * 128 + x] = ((40f - d) / 12f).coerceIn(0f, 1f)
        }
        Compositor.paint(photo, output, listOf(FaceLayer(space, rgb, alpha, LayerKind.RENDERED, 1, 1f)), grain = 0f)
        // Outside the layer's bounds nothing changed at all.
        for (y in 0 until h) for (x in 0 until w) {
            val inside = x in 55..130 && y in 35..110
            if (!inside) assertEquals(photo.pixels[y * w + x], output.pixels[y * w + x], "pixel $x,$y changed")
        }
        // The centre took the new colour; the edge blends smoothly (no hard step anywhere).
        val out = output.readRegion(IntRect(0, 0, w, h))
        assertEquals(200f, out[0, 92, 72], 1f)
        var maxStep = 0f
        for (x in 60 until 125) maxStep = maxOf(maxStep, abs(out[1, x + 1, 72] - out[1, x, 72]))
        assertTrue(maxStep < 25f, "seam step $maxStep")
    }

    @Test
    fun blurLayerCoversTheFace() {
        val n = 96
        val img = FloatImage(n, n, 3)
        for (i in img.data.indices) img.data[i] = if ((i / 3) % 2 == 0) 255f else 0f
        val layer = Compositor.blurLayer(img, WorkSpace(Affine.IDENTITY, n, aligned = false), 1, 1f)
        assertTrue(layer.alpha[0, n / 2, n / 2] > 0.99f)
        assertTrue(layer.alpha[0, 0, 0] < 0.01f)
        // Heavy blur: almost no contrast left in the middle.
        val c = layer.rgb
        assertTrue(abs(c[0, n / 2, n / 2] - c[0, n / 2 + 1, n / 2]) < 5f)
    }

    @Test
    fun blurNeverCoversARenderedFace() {
        val w = 200; val h = 160
        val photo = IntArrayImage(w, h)
        for (y in 0 until h) for (x in 0 until w) photo.pixels[y * w + x] = argb(100f, 90f, 80f)
        val output = photo.copy()
        // A rendered face: a flat 200 disc around photo (92, 72).
        val near = WorkSpace(Affine.scale(2.0).after(Affine.translate(-60.0, -40.0)), 128, aligned = true)
        val rgb = FloatImage(128, 128, 3).fill(200f)
        val alpha = FloatImage.mask(128, 128)
        for (y in 0 until 128) for (x in 0 until 128) {
            val d = sqrt(((x - 64f) * (x - 64f) + (y - 64f) * (y - 64f)).toDouble()).toFloat()
            alpha.data[y * 128 + x] = ((40f - d) / 12f).coerceIn(0f, 1f)
        }
        val rendered = FaceLayer(near, rgb, alpha, LayerKind.RENDERED, 1, 100f)
        // A blurred face whose ellipse overlaps it, and which sorts later (a bigger box).
        val behind = WorkSpace(Affine.translate(-80.0, -40.0), 96, aligned = false)
        val blurred = Compositor.blurLayer(photo.readRegion(IntRect(80, 40, 176, 136)), behind, 2, 1000f)
        // Order of the list must not matter.
        Compositor.paint(photo, output, listOf(blurred, rendered), grain = 0f)
        val out = output.readRegion(IntRect(0, 0, w, h))
        // Inside the rendered face's core the new colour survives untouched.
        assertEquals(200f, out[0, 92, 72], 1f)
        assertEquals(200f, out[0, 100, 72], 1f)
        // The blurred area outside it is a blur of what was painted, never darker than the original grey.
        assertTrue(out[0, 150, 100] >= 99f, "blur pulled in original-only content: ${out[0, 150, 100]}")
    }
}
