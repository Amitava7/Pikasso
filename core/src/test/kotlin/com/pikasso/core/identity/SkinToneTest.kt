package com.pikasso.core.identity

import com.pikasso.core.composite.FaceParser
import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class SkinToneTest {

    private val size = 512
    private val kps = FaceTemplates.ffhq(size)

    private fun solid(rgb: FloatArray) = FloatImage(size, size, 3).also { img ->
        for (c in 0 until 3) for (i in 0 until size * size) img.data[c * size * size + i] = rgb[c]
    }

    private fun lab(rgb: FloatArray) = ImageOps.rgbToLab(FloatImage(1, 1, 3, rgb.copyOf())).data

    @Test
    fun measuresTheSkinAboveTheNose() {
        val skin = floatArrayOf(200f, 150f, 120f)
        val img = solid(skin)
        // A dark beard below the nose must not count.
        for (c in 0 until 3) for (y in 330 until size) for (x in 0 until size) img.data[c * size * size + y * size + x] = 40f
        val labels = ByteArray(size * size) { FaceParser.SKIN.toByte() }
        val tone = assertNotNull(SkinTone.measure(img, labels, kps))
        val want = lab(skin)
        for (c in 0 until 3) assertEquals(want[c], tone[c], 0.5f)
    }

    @Test
    fun skipsExcludedPixelsAndNeedsEnoughSkin() {
        val img = solid(floatArrayOf(90f, 60f, 45f))
        val labels = ByteArray(size * size) { FaceParser.HAIR.toByte() }
        assertNull(SkinTone.measure(img, labels, kps), "no skin labelled")
        val skinLabels = ByteArray(size * size) { FaceParser.SKIN.toByte() }
        val everything = FloatImage.mask(size, size, 1f)
        assertNull(SkinTone.measure(img, skinLabels, kps, exclude = everything), "all excluded")
    }

    @Test
    fun distanceComparesLightnessOnlyForGreyTones() {
        val light = floatArrayOf(70f, 14f, 16f)
        val dark = floatArrayOf(40f, 14f, 12f)
        assertTrue(SkinTone.distance(light, dark) > SkinTone.MATCH)
        assertTrue(SkinTone.distance(light, floatArrayOf(66f, 12f, 15f)) < SkinTone.MATCH)
        // A black-and-white tone has no a*, b*: lightness only, plus a penalty against a colour one.
        val grey = floatArrayOf(68f, 0.5f, 0.8f)
        assertEquals(1.2f, SkinTone.distance(light, grey), 1e-4f)
        assertEquals(3.8f, SkinTone.distance(grey, dark), 1e-4f)
        assertEquals(0.3f, SkinTone.distance(grey, floatArrayOf(65f, 0.2f, -0.4f)), 1e-4f)
    }
}
