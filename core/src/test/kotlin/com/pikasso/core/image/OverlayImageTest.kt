package com.pikasso.core.image

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class OverlayImageTest {
    private fun randomImage(w: Int, h: Int, seed: Int) = IntArrayImage(w, h, IntArray(w * h) { Random(seed + it).nextInt() })

    @Test
    fun behavesLikeACopyAndLeavesTheBaseAlone() {
        val rnd = Random(7)
        val base = randomImage(301, 197, 1)
        val pristine = base.copy()
        val overlay = OverlayImage(base, tile = 64)
        val reference = base.copy()
        repeat(200) {
            val x = rnd.nextInt(base.width); val y = rnd.nextInt(base.height)
            val w = rnd.nextInt(1, base.width - x + 1); val h = rnd.nextInt(1, base.height - y + 1)
            if (rnd.nextBoolean()) {
                val src = IntArray(w * h + 5) { rnd.nextInt() }
                overlay.setPixels(src, 5, w, x, y, w, h)
                reference.setPixels(src, 5, w, x, y, w, h)
            } else {
                val a = IntArray(w * h + 3); val b = IntArray(w * h + 3)
                overlay.getPixels(a, 3, w, x, y, w, h)
                reference.getPixels(b, 3, w, x, y, w, h)
                assertContentEquals(b, a)
            }
        }
        assertContentEquals(pristine.pixels, base.pixels, "writes must not reach the base image")
        val target = base.copy()
        overlay.applyTo(target)
        assertContentEquals(reference.pixels, target.pixels)
    }

    @Test
    fun onlyTouchedTilesAreAllocated() {
        val base = randomImage(1000, 800, 2)
        val overlay = OverlayImage(base, tile = 256)
        val patch = IntArray(10 * 10) { 0xFF00FF00.toInt() }
        overlay.setPixels(patch, 0, 10, 250, 250, 10, 10) // spans 4 tiles
        assertEquals(4, overlay.dirtyTiles)
        val out = IntArray(1)
        overlay.getPixels(out, 0, 1, 255, 255, 1, 1)
        assertEquals(0xFF00FF00.toInt(), out[0])
        overlay.getPixels(out, 0, 1, 900, 700, 1, 1)
        assertEquals(base.pixels[700 * 1000 + 900], out[0])
        assertTrue(overlay.dirtyTiles < 16)
    }
}
