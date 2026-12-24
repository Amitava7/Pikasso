package com.pikasso.core.composite

import com.pikasso.core.identity.Prng
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SkinTextureTest {
    private val n = 512
    private val config = SkinTexture.Config(1f, 8f, 0.25f)
    private val all = FloatImage.mask(n, n, 1f)

    private fun flat(v: Float) = FloatImage(n, n, 3, FloatArray(3 * n * n) { v })

    private fun pores(level: Float, sd: Float): FloatImage {
        val r = Prng(5)
        val noise = FloatArray(n * n) { r.nextGaussian().toFloat() * sd }
        return FloatImage(n, n, 3, FloatArray(3 * n * n) { level + noise[it % (n * n)] })
    }

    private fun stats(img: FloatImage, x0: Int, x1: Int): Pair<Double, Double> {
        val v = ArrayList<Double>()
        for (y in 100 until 400) for (x in x0 until x1) v += img.data[y * n + x].toDouble()
        val m = v.average()
        return m to sqrt(v.sumOf { (it - m) * (it - m) } / v.size)
    }

    @Test
    fun poresComeBackWithoutChangingTheTone() {
        val (mean, sd) = stats(SkinTexture.transfer(flat(120f), pores(150f, 6f), all, config), 100, 400)
        assertEquals(120.0, mean, 1.0)
        // 6 on 150 is the same relative texture as about 4.9 on 120.
        assertTrue(sd in 4.0..5.5, "texture $sd")
    }

    @Test
    fun nothingChangesOffTheSkin() {
        val half = FloatImage(n, n, 1, FloatArray(n * n) { if (it % n < n / 2) 1f else 0f })
        val out = SkinTexture.transfer(flat(120f), pores(150f, 6f), half, config)
        assertTrue(stats(out, 60, 200).second > 3.5)
        assertEquals(0.0, stats(out, 300, 500).second, 1e-3)
    }

    @Test
    fun shapeEdgesDoNotGhost() {
        // A soft light-to-shadow edge, like the side of a nose: shape, not texture.
        val step = ImageOps.gaussianBlur(FloatImage(n, n, 3, FloatArray(3 * n * n) { if (it % n < n / 2) 200f else 60f }), 4f)
        val out = SkinTexture.transfer(flat(120f), step, all, config)
        assertTrue(out.data.maxOf { abs(it - 120f) } < 14f, "ghost ${out.data.maxOf { abs(it - 120f) }}")
    }

    @Test
    fun strengthZeroIsUntouched() {
        val face = flat(120f)
        assertTrue(SkinTexture.transfer(face, pores(150f, 6f), all, SkinTexture.Config(0f, 8f, 0.25f)) === face)
    }
}
