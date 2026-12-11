package com.pikasso.core.composite

import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.identity.FacialHair
import com.pikasso.core.identity.Prng
import com.pikasso.core.image.FloatImage
import kotlin.test.Test
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Glasses frames and beards found on synthetic faces in the FFHQ 512 layout. */
class GlassesAndBeardTest {

    private val size = 512
    private val skinRgb = floatArrayOf(205f, 150f, 120f)

    private fun face(seed: Long = 1): FloatImage {
        val r = Prng(seed)
        val img = FloatImage(size, size, 3)
        for (c in 0 until 3) for (i in 0 until size * size) img.data[c * size * size + i] = skinRgb[c] + 3f * r.nextGaussian().toFloat()
        return img
    }

    private fun paint(img: FloatImage, x0: Int, y0: Int, x1: Int, y1: Int, rgb: FloatArray, noise: Float = 0f, seed: Long = 9) {
        val r = Prng(seed)
        for (y in y0 until y1) for (x in x0 until x1) for (c in 0 until 3) {
            img.data[c * size * size + y * size + x] = (rgb[c] + noise * r.nextGaussian().toFloat()).coerceIn(0f, 255f)
        }
    }

    private fun label(labels: ByteArray, x0: Int, y0: Int, x1: Int, y1: Int, cls: Int) {
        for (y in y0 until y1) for (x in x0 until x1) labels[y * size + x] = cls.toByte()
    }

    private fun skinLabels() = ByteArray(size * size) { FaceParser.SKIN.toByte() }

    private val eyes = FaceTemplates.ffhq(size).let { floatArrayOf(it[0], it[1], it[2], it[3]) }

    /** Two lenses with 8 px dark rims and a bridge; parsing labels the whole glasses as one blob, as BiSeNet does. */
    private fun glasses(img: FloatImage, labels: ByteArray, lens: FloatArray? = null) {
        val dark = floatArrayOf(30f, 28f, 30f)
        for ((x0, x1) in listOf(140 to 250, 262 to 372)) {
            paint(img, x0, 200, x1, 208, dark); paint(img, x0, 272, x1, 280, dark)
            paint(img, x0, 200, x0 + 8, 280, dark); paint(img, x1 - 8, 200, x1, 280, dark)
            if (lens != null) paint(img, x0 + 8, 208, x1 - 8, 272, lens)
            label(labels, x0 - 3, 197, x1 + 3, 283, FaceParser.GLASSES)
        }
        paint(img, 250, 214, 262, 222, dark)
        label(labels, 250, 211, 262, 225, FaceParser.GLASSES)
        // The eyes behind the lenses.
        for (e in 0 until 2) {
            val cx = eyes[e * 2].toInt()
            val cy = eyes[e * 2 + 1].toInt()
            paint(img, cx - 20, cy - 7, cx + 20, cy + 7, floatArrayOf(235f, 230f, 225f))
            paint(img, cx - 7, cy - 7, cx + 7, cy + 7, floatArrayOf(60f, 40f, 30f))
        }
    }

    private fun at(m: FloatImage, x: Int, y: Int) = m.data[y * size + x]

    @Test
    fun keepsTheFramesButNotTheEyesOrLenses() {
        val img = face()
        val labels = skinLabels()
        glasses(img, labels)
        val frames = assertNotNull(GlassesFrames.mask(img, labels, eyes))
        // Rims and bridge.
        for ((x, y) in listOf(143 to 240, 195 to 203, 195 to 276, 247 to 240, 256 to 218, 300 to 203, 369 to 250)) {
            assertTrue(at(frames, x, y) > 0.8f, "frame at $x,$y: ${at(frames, x, y)}")
        }
        // The eyes and the skin seen through the lenses go to the new face.
        for ((x, y) in listOf(193 to 240, 319 to 240, 230 to 265, 160 to 215, 350 to 262)) {
            assertTrue(at(frames, x, y) < 0.2f, "lens at $x,$y: ${at(frames, x, y)}")
        }
        // And skin outside the glasses is untouched.
        assertTrue(at(frames, 256, 400) == 0f && at(frames, 100, 240) == 0f)
    }

    @Test
    fun keepsSunglassesWhole() {
        val img = face()
        val labels = skinLabels()
        glasses(img, labels, lens = floatArrayOf(35f, 38f, 45f))
        val frames = assertNotNull(GlassesFrames.mask(img, labels, eyes))
        for ((x, y) in listOf(193 to 240, 319 to 240, 230 to 265, 143 to 240)) {
            assertTrue(at(frames, x, y) > 0.8f, "sunglasses at $x,$y: ${at(frames, x, y)}")
        }
    }

    @Test
    fun noGlassesNoFrames() {
        assertNull(GlassesFrames.mask(face(), skinLabels(), eyes))
    }

    @Test
    fun maskerCutsTheFramesOutOfThePasteMask() {
        val img = face()
        val labels = skinLabels()
        glasses(img, labels)
        val parser = object : FaceParser {
            override fun parse(face: FloatImage) = labels
        }
        val mask = FaceMasker(parser, null).build(img, FloatImage.mask(size, size, 1f), MaskConfig(), aligned = true)
        assertTrue(mask.glasses)
        assertTrue(at(mask.alpha, 143, 240) < 0.2f, "rim stays original")
        assertTrue(at(mask.alpha, 193, 240) > 0.8f, "eye gets the new face")
        val keep = FaceMasker(parser, null).build(img, FloatImage.mask(size, size, 1f), MaskConfig(keepGlassesFrames = false), aligned = true)
        assertTrue(at(keep.alpha, 143, 240) > 0.8f, "with the option off the new face covers the rim")
    }

    /** FFHQ keypoints with lips labelled where the template puts the mouth. */
    private fun lowerFace(beard: Boolean): Triple<FloatImage, ByteArray, FloatArray> {
        val img = face(3)
        val labels = skinLabels()
        val kps = FaceTemplates.ffhq(size)
        label(labels, 240, 285, 275, 318, FaceParser.NOSE)
        paint(img, 215, 360, 300, 369, floatArrayOf(190f, 95f, 95f)); label(labels, 215, 360, 300, 369, FaceParser.U_LIP)
        paint(img, 215, 372, 300, 383, floatArrayOf(195f, 100f, 100f)); label(labels, 215, 372, 300, 383, FaceParser.L_LIP)
        label(labels, 215, 369, 300, 372, FaceParser.MOUTH)
        if (beard) {
            val hair = floatArrayOf(85f, 58f, 42f)
            paint(img, 205, 334, 310, 357, hair, noise = 28f, seed = 4)
            paint(img, 185, 392, 330, 470, hair, noise = 28f, seed = 5)
            paint(img, 150, 340, 185, 450, hair, noise = 28f, seed = 6)
            paint(img, 330, 340, 365, 450, hair, noise = 28f, seed = 7)
        }
        return Triple(img, labels, kps)
    }

    @Test
    fun findsABeardAndWhereItIs() {
        val (img, labels, kps) = lowerFace(beard = true)
        val a = assertNotNull(FacialHair.analyse(img, labels, kps))
        assertTrue(a.present, "score ${a.score}")
        var chin = 0f; var n = 0
        for (y in 400 until 460) for (x in 200 until 315) { chin += at(a.mask, x, y); n++ }
        assertTrue(chin / n > 0.6f, "chin covered ${chin / n}")
        assertTrue(at(a.mask, 256, 345) > 0.5f, "moustache")
        assertTrue(at(a.mask, 256, 365) < 0.3f, "lips stay the new face's")
        assertTrue(at(a.mask, 160, 260) == 0f, "cheeks above the beard line")
    }

    @Test
    fun cleanShavenFaceHasNoBeard() {
        val (img, labels, kps) = lowerFace(beard = false)
        val a = assertNotNull(FacialHair.analyse(img, labels, kps))
        assertTrue(!a.present, "score ${a.score}")
        var sum = 0f
        for (v in a.mask.data) sum += v
        assertTrue(sum / a.mask.data.size < 0.01f, "mask mean ${sum / a.mask.data.size}")
    }
}
