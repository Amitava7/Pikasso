package com.pikasso.core.identity

import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class DonorBankTest {

    private fun unit(seed: Long): FloatArray {
        val r = Prng(seed)
        return Embeddings.normalised(FloatArray(512) { r.nextGaussian().toFloat() })
    }

    /** A vector at cosine [cos] to [base], in a seeded direction. */
    private fun near(base: FloatArray, cos: Float, seed: Long): FloatArray =
        IdentityMixer.rotateAway(base, unit(seed), Math.toDegrees(kotlin.math.acos(cos.toDouble())).toFloat())

    private fun encode(donors: List<DonorBank.Donor>, version: Int = 2): ByteArray {
        val skin = if (version >= 2) 12 else 0
        val buf = ByteBuffer.allocate(16 + donors.size * (4 + skin + 512 * 4)).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("PKDN".toByteArray())
        buf.putInt(version).putInt(donors.size).putInt(512)
        for (d in donors) {
            buf.put(((if (d.male) 1 else 0) or (if (d.beard) 2 else 0)).toByte())
            buf.put(d.age.toByte())
            buf.putShort(0)
            if (version >= 2) for (v in d.skin ?: floatArrayOf(60f, 15f, 15f)) buf.putFloat(v)
            for (v in d.embedding) buf.putFloat(v)
        }
        return buf.array()
    }

    private val face = unit(1)

    // Ten bearded men, getting further from the face; three clean-shaven men; three women.
    private val bank = DonorBank(
        (0 until 10).map { DonorBank.Donor(it, near(face, 0.30f - 0.02f * it, 100L + it), male = true, beard = true, age = 30 + it) } +
            (10 until 13).map { DonorBank.Donor(it, near(face, 0.35f, 100L + it), male = true, beard = false, age = 40) } +
            (13 until 16).map { DonorBank.Donor(it, near(face, 0.40f, 100L + it), male = false, beard = false, age = 35) },
    )

    @Test
    fun readsBothVersions() {
        val v1 = DonorBank.read(ByteArrayInputStream(encode(bank.donors, version = 1)))
        assertEquals(bank.size, v1.size)
        assertNull(v1.donors[0].skin)
        val v2 = DonorBank.read(ByteArrayInputStream(encode(bank.donors, version = 2)))
        assertContentEquals(floatArrayOf(60f, 15f, 15f), v2.donors[0].skin)
    }

    @Test
    fun skinToneAndAgeDecideWhoIsClosest() {
        // Same gender and beard; the embedding barely matters next to complexion and age.
        val light = floatArrayOf(70f, 12f, 14f)
        val dark = floatArrayOf(38f, 12f, 10f)
        val donors = listOf(
            DonorBank.Donor(0, near(face, 0.30f, 1), true, true, 30, dark),
            DonorBank.Donor(1, near(face, 0.05f, 2), true, true, 30, light),
            DonorBank.Donor(2, near(face, 0.10f, 3), true, true, 65, light),
        )
        val b = DonorBank(donors)
        assertEquals(listOf(1, 2, 0), b.nearest(face, true, true, 3, skin = floatArrayOf(68f, 13f, 14f), age = 32f).map { it.id })
        assertEquals(listOf(0, 1, 2), b.nearest(face, true, true, 3, skin = floatArrayOf(40f, 12f, 11f), age = 32f).map { it.id })
        assertEquals(2, b.nearest(face, true, true, 1, skin = light, age = 66f).single().id)
        // Without a skin tone or age the embedding orders them.
        assertEquals(0, b.nearest(face, true, true, 1).single().id)
    }

    @Test
    fun readsWhatTheToolWrites() {
        val read = DonorBank.read(ByteArrayInputStream(encode(bank.donors)))
        assertEquals(bank.size, read.size)
        for ((a, b) in bank.donors.zip(read.donors)) {
            assertEquals(a.id, b.id)
            assertEquals(a.male, b.male)
            assertEquals(a.beard, b.beard)
            assertEquals(a.age, b.age)
            for (i in 0 until 512) assertEquals(a.embedding[i], b.embedding[i], 1e-6f)
        }
        val bytes = encode(bank.donors)
        assertFailsWith<IllegalArgumentException> { DonorBank.read(ByteArrayInputStream(bytes.copyOf(bytes.size - 4))) }
        assertFailsWith<IllegalArgumentException> { DonorBank.read(ByteArrayInputStream("PKPB".toByteArray() + bytes.copyOfRange(4, bytes.size))) }
    }

    @Test
    fun bundledBankIsUsable() {
        val b = DonorBank.bundled() ?: return // built by tools/make_donor_bank.py; absent only in a fresh checkout
        assertTrue(b.size >= 50, "only ${b.size} donors")
        assertTrue(b.donors.count { it.male && it.beard } >= 30)
        assertTrue(b.donors.any { !it.male })
        for (d in b.donors) assertEquals(1f, Embeddings.norm(d.embedding), 1e-3f)
    }

    @Test
    fun nearestKeepsGenderAndBeard() {
        val men = bank.nearest(face, male = true, beard = true, count = 4)
        assertEquals(listOf(0, 1, 2, 3), men.map { it.id }, "bearded men, nearest first")
        val clean = bank.nearest(face, male = true, beard = false, count = 4)
        assertEquals(setOf(10, 11, 12), clean.map { it.id }.toSet())
        val women = bank.nearest(face, male = false, beard = false, count = 8)
        assertTrue(women.all { !it.male })
        // Gender is never relaxed, even when no donor of that gender exists.
        val noWomen = DonorBank(bank.donors.filter { it.male })
        assertTrue(noWomen.nearest(face, male = false, beard = false, count = 4).isEmpty())
        // Beard is, when no man with the face's beard exists.
        val noClean = DonorBank(bank.donors.filter { it.beard || !it.male })
        assertTrue(noClean.nearest(face, male = true, beard = false, count = 3).all { it.male })
    }

    @Test
    fun excludedDonorsAreSkippedWhileOthersRemain() {
        val got = bank.nearest(face, male = true, beard = true, count = 4, exclude = setOf(0, 1))
        assertEquals(listOf(2, 3, 4, 5), got.map { it.id })
        // Too few left: excluded donors come back rather than running out.
        val few = bank.nearest(face, male = true, beard = false, count = 3, exclude = setOf(10, 11))
        assertEquals(3, few.size)
    }

    @Test
    fun directionsAreSeededAndKeepTraits() {
        val dirs = DonorDirections(bank, pool = 6)
        val a = (0 until 6).map { dirs.direction(face, true, true, seed = 7, candidate = it, exclude = emptySet())!! }
        val again = (0 until 6).map { dirs.direction(face, true, true, seed = 7, candidate = it, exclude = emptySet())!! }
        assertEquals(a.map { it.donorIds }, again.map { it.donorIds })
        // The first six candidates are the six nearest bearded men, each once.
        assertEquals((0 until 6).toSet(), a.flatMap { it.donorIds }.toSet())
        // Another seed orders them differently.
        val b = (0 until 6).map { dirs.direction(face, true, true, seed = 8, candidate = it, exclude = emptySet())!!.donorIds.single() }
        assertNotEquals(a.map { it.donorIds.single() }, b)
        // Past the pool: blends of two of them, unit length and still near the face's look.
        val blend = dirs.direction(face, true, true, seed = 7, candidate = 9, exclude = emptySet())!!
        assertEquals(2, blend.donorIds.size)
        assertTrue(blend.donorIds.all { it in 0 until 6 })
        assertEquals(1f, Embeddings.norm(blend.vector), 1e-4f)
        // No donor of the face's gender: no direction, so the caller falls back to random ones.
        assertNull(DonorDirections(DonorBank(bank.donors.filter { it.male })).direction(face, false, false, 1, 0, emptySet()))
    }

    @Test
    fun firstChoiceDoesNotDependOnExactRank() {
        // The same person in another photo: slightly different embedding, same nearest donors.
        val dirs = DonorDirections(bank, pool = 10)
        val other = near(face, 0.97f, 55)
        val first = dirs.direction(face, true, true, seed = 3, candidate = 0, exclude = emptySet())!!.donorIds
        val firstOther = dirs.direction(other, true, true, seed = 3, candidate = 0, exclude = emptySet())!!.donorIds
        assertEquals(first, firstOther)
    }

    @Test
    fun rotatingTowardADonorKeepsTheAngle() {
        val d = bank.donors[0]
        for (theta in floatArrayOf(40f, 80f, 95f)) {
            val t = IdentityMixer.rotateAway(face, d.embedding, theta)
            assertEquals(theta, IdentityMixer.angleDeg(t, face), 0.05f)
            // The target lies in the plane of the face and the donor, on the donor's side.
            assertTrue(Embeddings.dot(t, d.embedding) > Embeddings.dot(face, d.embedding) - 1e-4f || theta > 90f)
        }
        val full = IdentityMixer.angleDeg(face, d.embedding)
        val atDonor = IdentityMixer.rotateAway(face, d.embedding, full)
        assertTrue(abs(Embeddings.dot(atDonor, d.embedding) - 1f) < 1e-4f, "rotating by the full angle lands on the donor")
    }

    @Test
    fun traitsTrustAConfidentClassifierOverABeard() {
        val beard = FacialHair.Analysis(FacialHair.STRONG + 0.5f, com.pikasso.core.image.FloatImage(4, 4, 1))
        val faint = FacialHair.Analysis((FacialHair.PRESENT + FacialHair.STRONG) / 2f, com.pikasso.core.image.FloatImage(4, 4, 1))
        val noBeard = FacialHair.Analysis(FacialHair.PRESENT - 1f, com.pikasso.core.image.FloatImage(4, 4, 1))
        assertTrue(Traits.of(0.95f, 30f, beard, false).let { it.male && it.beard })
        assertTrue(Traits.of(0.95f, 30f, noBeard, false).let { it.male && !it.beard })
        // An unsure classifier plus a visible beard: a man.
        assertTrue(Traits.of(0.35f, 30f, beard, false).male)
        // A confident "female" is not overruled by something that looks like stubble.
        assertTrue(Traits.of(0.1f, 30f, beard, false).let { !it.male && !it.beard })
        assertTrue(Traits.of(null, null, null, true).let { it.male && !it.beard && it.glasses && !it.genderCertain })
        // Unsure readings stay unsure unless a beard settles them.
        assertTrue(Traits.of(0.95f, 30f, noBeard, false).genderCertain)
        assertTrue(Traits.of(0.12f, 30f, noBeard, false).genderCertain)
        assertTrue(!Traits.of(0.65f, 30f, noBeard, false).genderCertain)
        assertTrue(Traits.of(0.35f, 30f, beard, false).let { it.male && it.genderCertain })
        // A faint "beard" (a chin shadow) is kept as a beard but settles nothing.
        assertTrue(Traits.of(0.65f, 30f, faint, false).let { it.male && it.beard && !it.genderCertain })
        assertTrue(!Traits.of(0.4f, 30f, faint, false).male)
        assertNotNull(Traits.of(0.5f, null, null, false))
    }

    @Test
    fun donorIdsSurviveRoundTripInOrder() {
        val read = DonorBank.read(ByteArrayInputStream(encode(bank.donors)))
        assertContentEquals(bank.donors.map { it.id }.toIntArray(), read.donors.map { it.id }.toIntArray())
    }
}
