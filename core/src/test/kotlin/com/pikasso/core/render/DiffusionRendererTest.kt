package com.pikasso.core.render

import com.pikasso.core.face.Attributes
import com.pikasso.core.face.Gender
import com.pikasso.core.face.HeadPose
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class DiffusionRendererTest {

    @Test
    fun noiseScheduleMatchesStableDiffusion() {
        // Reference values from diffusers' LCMScheduler with SD 1.5's scaled_linear betas.
        val ac = LcmScheduler.alphasCumprod
        assertEquals(0.99914998, ac[0], 1e-7)
        assertEquals(0.27766943, ac[499], 1e-6)
        assertEquals(0.00466010, ac[999], 1e-7)
    }

    @Test
    fun timestepsMatchDiffusers() {
        assertContentEquals(intArrayOf(999, 759, 499, 259), LcmScheduler.timesteps(4))
        assertContentEquals(intArrayOf(999, 839, 679, 499, 339, 179), LcmScheduler.timesteps(6))
        assertContentEquals(intArrayOf(999, 879, 759, 639, 499, 379, 259, 139), LcmScheduler.timesteps(8))
        // Part-way starts, as diffusers' set_timesteps(6, strength=...).
        assertContentEquals(intArrayOf(739, 619, 499, 379, 259, 139), LcmScheduler.timesteps(6, 0.75f))
        assertContentEquals(intArrayOf(879, 739, 599, 439, 299, 159), LcmScheduler.timesteps(6, 0.88f))
        assertContentEquals(intArrayOf(599, 499, 399, 299, 199, 99), LcmScheduler.timesteps(6, 0.6f))
    }

    @Test
    fun stepMatchesDiffusers() {
        val x = floatArrayOf(0.5f, -1f, 2f, 0f)
        val eps = floatArrayOf(0.1f, 0.2f, -0.3f, 0.4f)
        val noise = floatArrayOf(1f, -0.5f, 0.25f, 0f)
        val mid = LcmScheduler.step(x, eps, 999, 839, noise)
        val expected = floatArrayOf(1.929824f, -3.319261f, 5.66326f, -0.940091f)
        for (i in x.indices) assertEquals(expected[i], mid[i], 1e-4f)
        val last = LcmScheduler.step(x, eps, 179, -1, null)
        val expectedLast = floatArrayOf(0.511866f, -1.232666f, 2.413098f, -0.208934f)
        for (i in x.indices) assertEquals(expectedLast[i], last[i], 1e-4f)
    }

    @Test
    fun promptBankRoundTripAndFallbacks() {
        val tokens = 3
        val dim = 2
        val keys = listOf("man|young|beard|profile", "man|young|none|profile", "woman|old|none|up", "person|young|none|profile", "negative")
        val out = ByteArrayOutputStream()
        out.write("PKPB".toByteArray())
        val header = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putInt(1).putInt(keys.size).putInt(tokens).putInt(dim)
        out.write(header.array())
        for ((n, k) in keys.withIndex()) {
            val kb = k.toByteArray()
            out.write(ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(kb.size.toShort()).array())
            out.write(kb)
            val v = ByteBuffer.allocate(tokens * dim * 4).order(ByteOrder.LITTLE_ENDIAN)
            repeat(tokens * dim) { v.putFloat(n + it / 10f) }
            out.write(v.array())
        }
        val f = File.createTempFile("prompts", ".bin")
        try {
            f.writeBytes(out.toByteArray())
            val bank = PromptBank.read(f)
            assertEquals(keys.toSet(), bank.keys)
            assertEquals(2.5f, assertNotNull(bank["woman|old|none|up"])[5], 1e-6f)

            val man = Attributes(Gender.MALE, 28f, 0.95f)
            val profile = HeadPose(80f, 0f, 0f)
            assertEquals("man|young|beard|profile", bank.forFace(man, profile, beard = true).first)
            // No prompt for an old bearded man looking down: falls back to the generic profile prompt.
            assertEquals("person|young|none|profile", bank.forFace(Attributes(Gender.MALE, 70f, 0.95f), HeadPose(5f, -50f, 0f), beard = true).first)
            assertEquals("woman|old|none|up", bank.forFace(Attributes(Gender.FEMALE, 66f, 0.04f), HeadPose(10f, 45f, 0f), beard = true).first)
        } finally {
            f.delete()
        }
    }

    @Test
    fun promptKeysCoverViewsAndAges() {
        assertEquals("man|child|none|profile", PromptBank.keyFor(Attributes(Gender.MALE, 8f, 0.93f), HeadPose(-75f, 0f, 0f), beard = true))
        assertEquals("woman|middle|none|threeq", PromptBank.keyFor(Attributes(Gender.FEMALE, 40f, 0.05f), HeadPose(40f, 0f, 0f), beard = false))
        // An unsure gender call is left to the identity conditioning, unless the pipeline decided it.
        assertEquals("person|young|none|profile", PromptBank.keyFor(Attributes(Gender.MALE, 30f, 0.7f), HeadPose(80f, 0f, 0f), beard = true))
        assertEquals("man|young|beard|profile", PromptBank.keyFor(Attributes(Gender.MALE, 30f, 0.7f), HeadPose(80f, 0f, 0f), beard = true, male = true))
        assertEquals("woman|young|none|profile", PromptBank.keyFor(Attributes(Gender.MALE, 30f, 0.7f), HeadPose(80f, 0f, 0f), beard = true, male = false))
        assertEquals("person|young|none|down", PromptBank.keyFor(null, HeadPose(0f, -45f, 0f), beard = false))
    }

    @Test
    fun landmarkOutlineFillsTheFace() {
        // A square of points with some inside: the hull is the four corners, and the mask fills it.
        val pts = floatArrayOf(100f, 100f, 300f, 100f, 300f, 300f, 100f, 300f, 200f, 200f, 150f, 250f, 120f, 180f)
        val hull = DiffusionProfileRenderer.convexHull(pts)
        assertEquals(8, hull.size)
        val m = DiffusionProfileRenderer.polygonMask(hull, 512)
        assertEquals(1f, m.data[200 * 512 + 200])
        assertEquals(1f, m.data[110 * 512 + 290])
        assertEquals(0f, m.data[320 * 512 + 200])
        assertEquals(0f, m.data[200 * 512 + 50])
        val area = m.data.count { it > 0.5f }
        assertTrue(area in 39000..41000, "area $area")
    }
}
