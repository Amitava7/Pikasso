package com.pikasso.core.image

import com.pikasso.core.geometry.Affine
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ImageOpsTest {

    private fun ramp(w: Int, h: Int, ch: Int = 3) = FloatImage(w, h, ch).also { img ->
        for (c in 0 until ch) for (y in 0 until h) for (x in 0 until w) img[c, x, y] = (x * 3 + y * 5 + c * 40).toFloat() % 256f
    }

    @Test
    fun identityWarpIsExact() {
        val src = ramp(20, 15)
        for (interp in Interp.values()) {
            val out = ImageOps.warpAffine(src, Affine.IDENTITY, 20, 15, interp = interp)
            for (i in src.data.indices) assertEquals(src.data[i], out.data[i], 1e-3f, "$interp at $i")
        }
    }

    @Test
    fun integerShiftMovesPixels() {
        val src = ramp(20, 15)
        val out = ImageOps.warpAffine(src, Affine.translate(3.0, 2.0), 20, 15)
        assertEquals(src[0, 5, 5], out[0, 8, 7], 1e-4f)
        assertEquals(0f, out[0, 1, 1]) // constant border
    }

    @Test
    fun halfPixelShiftAverages() {
        val src = FloatImage(4, 1, 1, floatArrayOf(0f, 10f, 20f, 30f))
        val out = ImageOps.warpAffine(src, Affine.translate(-0.5, 0.0), 3, 1, Border.REPLICATE)
        assertContentEquals(floatArrayOf(5f, 15f, 25f), out.data)
    }

    @Test
    fun warpFromPixelsMatchesWarpOfFullImage() {
        val w = 300; val h = 200
        val px = IntArrayImage(w, h)
        for (y in 0 until h) for (x in 0 until w) px.pixels[y * w + x] = argb((x % 256).toFloat(), (y % 256).toFloat(), ((x + y) % 256).toFloat())
        val full = px.readRegion(IntRect.ofImage(px))
        val m = Affine.centreCrop(150.0, 100.0, 64, 0.8, 20.0)
        val a = ImageOps.warpFromPixels(px, m, 64, 64)
        val b = ImageOps.warpAffine(full, m, 64, 64)
        var maxDiff = 0f
        for (i in a.data.indices) maxDiff = maxOf(maxDiff, abs(a.data[i] - b.data[i]))
        assertTrue(maxDiff < 1e-3f, "max diff $maxDiff")
    }

    @Test
    fun warpFromPixelsPrefiltersBigShrinks() {
        // A 1-pixel checkerboard shrunk 4x must come out flat grey, not aliased.
        val w = 256; val h = 256
        val px = IntArrayImage(w, h)
        for (y in 0 until h) for (x in 0 until w) px.pixels[y * w + x] = if ((x + y) % 2 == 0) argb(255f, 255f, 255f) else argb(0f, 0f, 0f)
        val out = ImageOps.warpFromPixels(px, Affine.scale(0.25), 64, 64)
        for (y in 4 until 60) for (x in 4 until 60) assertEquals(127.5f, out[0, x, y], 2f)
    }

    @Test
    fun gaussianBlurKeepsFlatImagesAndMeans() {
        val flat = FloatImage.mask(40, 30, 77f)
        for (s in listOf(0.6f, 2f, 12f)) {
            val b = ImageOps.gaussianBlur(flat, s)
            for (v in b.data) assertEquals(77f, v, 1e-3f)
        }
        val r = ramp(64, 64, 1)
        assertEquals(r.mean(), ImageOps.gaussianBlur(r, 1.5f).mean(), 0.5)
    }

    @Test
    fun labRoundTrip() {
        val img = FloatImage(16, 16, 3)
        for (i in img.data.indices) img.data[i] = ((i * 37) % 256).toFloat()
        val back = ImageOps.labToRgb(ImageOps.rgbToLab(img))
        for (i in img.data.indices) assertEquals(img.data[i], back.data[i], 0.05f)
        // White is L=100, a=b=0.
        val white = FloatImage(1, 1, 3, floatArrayOf(255f, 255f, 255f))
        val lab = ImageOps.rgbToLab(white)
        assertEquals(100f, lab.data[0], 0.01f)
        assertEquals(0f, lab.data[1], 0.01f)
        assertEquals(0f, lab.data[2], 0.01f)
    }

    @Test
    fun downsampleBoxAverages() {
        val src = FloatImage(4, 2, 1, floatArrayOf(1f, 3f, 5f, 7f, 1f, 3f, 5f, 7f))
        assertContentEquals(floatArrayOf(2f, 6f), ImageOps.downsampleBox(src, 2).data)
        val px = IntArrayImage(5, 3)
        for (i in px.pixels.indices) px.pixels[i] = argb(10f * (i % 5), 0f, 0f)
        val d = ImageOps.downsampleBox(px, 2)
        assertEquals(3, d.width)
        assertEquals(2, d.height)
        assertEquals(5f, d[0, 0, 0], 1e-4f)
        assertEquals(40f, d[0, 2, 1], 1e-4f) // partial edge block averages what exists
    }

    @Test
    fun resizeIsPixelCentreAligned() {
        val src = FloatImage(4, 1, 1, floatArrayOf(0f, 10f, 20f, 30f))
        val up = ImageOps.resize(src, 8, 1)
        // cv2.resize INTER_LINEAR: first output pixel sits on source x = -0.25 -> replicated 0.
        assertEquals(0f, up.data[0], 1e-4f)
        assertEquals(2.5f, up.data[1], 1e-4f)
        assertEquals(30f, up.data[7], 1e-4f)
    }

    @Test
    fun morphologyGrowsAndShrinks() {
        val m = FloatImage.mask(9, 9)
        m[0, 4, 4] = 1f
        val d = ImageOps.dilate(m, 2)
        assertEquals(25, d.data.count { it == 1f })
        val e = ImageOps.erode(d, 2)
        assertEquals(1, e.data.count { it == 1f })
    }

    @Test
    fun rotate90FourTimesIsIdentity() {
        val img = IntArrayImage(3, 2, intArrayOf(1, 2, 3, 4, 5, 6))
        val r1 = ImageOps.rotate90(img, 1)
        assertEquals(2, r1.width)
        assertContentEquals(intArrayOf(4, 1, 5, 2, 6, 3), r1.pixels)
        var r = img
        repeat(4) { r = ImageOps.rotate90(r, 1) }
        assertContentEquals(img.pixels, r.pixels)
        assertContentEquals(ImageOps.rotate90(img, 3).pixels, ImageOps.rotate90(img, -1).pixels)
    }

    @Test
    fun regionReadWriteRoundTrip() {
        val px = IntArrayImage(10, 8)
        for (i in px.pixels.indices) px.pixels[i] = argb(i.toFloat(), (2 * i % 256).toFloat(), 7f)
        val rect = IntRect(2, 3, 7, 8)
        val region = px.readRegion(rect)
        val copy = IntArrayImage(10, 8)
        copy.writeRegion(region, 2, 3)
        for (y in 3 until 8) for (x in 2 until 7) assertEquals(px.pixels[y * 10 + x], copy.pixels[y * 10 + x])
    }
}
