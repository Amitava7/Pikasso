package com.pikasso.core.composite

import com.pikasso.core.geometry.Affine
import com.pikasso.core.identity.Prng
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SkinTextureTest {
    private val n = 512
    private val all = FloatImage.mask(n, n, 1f)
    private val none = FloatImage(n, n, 1)

    private fun flat(v: Float) = FloatImage(n, n, 3, FloatArray(3 * n * n) { v })

    private fun noisy(sd: Float, seed: Long = 5): FloatImage {
        val r = Prng(seed)
        val noise = FloatArray(n * n) { r.nextGaussian().toFloat() * sd }
        return FloatImage(n, n, 3, FloatArray(3 * n * n) { 150f + noise[it % (n * n)] })
    }

    /** [zoom]: photo pixels per work pixel; 4 is a close-up, 0.1 a face far away. */
    private fun grown(original: FloatImage, zoom: Double = 4.0, skin: FloatImage = all, lips: FloatImage = none, strength: Float = 1f, seed: Long = 1): FloatImage =
        flat(120f).also { SkinTexture.grow(it, original, skin, lips, Affine(1 / zoom, 0.0, 128.0, 0.0, 1 / zoom, 180.0), 512, strength, seed) }

    private fun stats(img: FloatImage, x0: Int = 60, x1: Int = 450): Pair<Double, Double> {
        val v = ArrayList<Double>()
        for (y in 60 until 450) for (x in x0 until x1) v += img.data[y * n + x].toDouble()
        val m = v.average()
        return m to sqrt(v.sumOf { (it - m) * (it - m) } / v.size)
    }

    @Test
    fun skinHasTextureAndKeepsItsTone() {
        for (zoom in listOf(1.0, 4.0, 8.0)) {
            val (mean, sd) = stats(grown(noisy(4f), zoom))
            assertEquals(120.0, mean, 2.0, "zoom $zoom")
            assertTrue(sd in 2.0..12.0, "zoom $zoom texture $sd")
        }
    }

    @Test
    fun noPepperDots() {
        val img = grown(noisy(4f))
        val (mean, sd) = stats(img)
        val dark = (0 until n * n).count { img.data[it] < mean - 4.5 * sd }
        assertTrue(dark < n * n / 20_000, "$dark stand-out dark pixels")
    }

    @Test
    fun sharperPhotosGetCrisperSkin() {
        val soft = ImageOps.gaussianBlur(noisy(4f), 3f)
        assertTrue(stats(grown(noisy(6f))).second > 1.2 * stats(grown(soft)).second)
    }

    @Test
    fun nothingOfTheOriginalsPatternIsCopied() {
        val original = noisy(6f)
        val out = grown(original)
        var xy = 0.0; var xx = 0.0; var yy = 0.0
        for (i in 0 until n * n) { val a = original.data[i] - 150.0; val b = out.data[i] - 120.0; xy += a * b; xx += a * a; yy += b * b }
        assertTrue(abs(xy / sqrt(xx * yy)) < 0.03, "correlation ${xy / sqrt(xx * yy)}")
    }

    @Test
    fun onlySkinAndLipsChange() {
        val half = FloatImage(n, n, 1, FloatArray(n * n) { if (it % n < n / 2) 1f else 0f })
        assertEquals(0.0, stats(grown(noisy(4f), skin = half), 270, 500).second, 1e-6)
        assertTrue(stats(grown(noisy(4f), skin = none, lips = half), 60, 240).second > 1.0)
    }

    @Test
    fun farAwayFacesAndStrengthZeroAreUntouched() {
        assertContentEquals(flat(120f).data, grown(noisy(4f), zoom = 0.1).data)
        assertContentEquals(flat(120f).data, grown(noisy(4f), strength = 0f).data)
    }

    @Test
    fun sameSeedSameSkin() {
        assertContentEquals(grown(noisy(4f)).data, grown(noisy(4f)).data)
    }
}
