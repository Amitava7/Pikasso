package com.pikasso.core.identity

import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class IdentityMixerTest {

    private fun randomUnit(seed: Long): FloatArray {
        val r = Prng(seed)
        return Embeddings.normalised(FloatArray(IdentityMixer.DIM) { r.nextGaussian().toFloat() })
    }

    /** A vector at cosine [cos] from [base]: the same person in another photo. */
    private fun near(base: FloatArray, cos: Float, seed: Long): FloatArray {
        val n = randomUnit(seed)
        val d = Embeddings.dot(n, base)
        val u = Embeddings.normalised(FloatArray(base.size) { n[it] - d * base[it] })
        val s = sqrt(1f - cos * cos)
        return Embeddings.normalised(FloatArray(base.size) { cos * base[it] + s * u[it] })
    }

    @Test
    fun prngMatchesReferenceXoshiro() {
        // Reference: xoshiro256** seeded by SplitMix64(42), computed independently.
        val r = Prng(42)
        assertEquals(1546998764402558742L, r.nextLong())
        assertEquals(6990951692964543102L, r.nextLong())
        assertEquals(-5902157311460992607L, r.nextLong())
    }

    @Test
    fun gaussiansLookGaussian() {
        val r = Prng(7)
        val n = 200_000
        var s = 0.0; var s2 = 0.0
        repeat(n) { val g = r.nextGaussian(); s += g; s2 += g * g }
        assertEquals(0.0, s / n, 0.01)
        assertEquals(1.0, s2 / n, 0.01)
    }

    @Test
    fun rotationLandsExactlyThetaAway() {
        val e = randomUnit(1)
        for (theta in listOf(0f, 15f, 30f, 45f, 60f, 75f, 90f)) {
            val t = IdentityMixer.target(e, seed = 1234, candidate = 0, thetaDeg = theta)
            assertEquals(1f, Embeddings.norm(t), 1e-5f)
            assertEquals(theta, IdentityMixer.angleDeg(e, t), 0.05f, "theta $theta")
        }
    }

    @Test
    fun deterministicPerSeedAndCandidate() {
        val e = randomUnit(2)
        val a = IdentityMixer.target(e, 99, 3, 70f)
        val b = IdentityMixer.target(e, 99, 3, 70f)
        assertContentEquals(a, b)
        val otherSeed = IdentityMixer.target(e, 100, 3, 70f)
        val otherCandidate = IdentityMixer.target(e, 99, 4, 70f)
        assertFalse(a.contentEquals(otherSeed))
        assertFalse(a.contentEquals(otherCandidate))
        // Different seeds give clearly different fakes, not small perturbations.
        assertTrue(Embeddings.cosine(a, otherSeed) < 0.5f)
    }

    @Test
    fun differentPeopleGetDifferentFakes() {
        // With one shared direction every face rotated 90 degrees would become the
        // same person. The seeded matrix keeps a group photo free of clones.
        val people = (0 until 6).map { randomUnit(100L + it) }
        val fakes = people.map { IdentityMixer.target(it, 5, 0, 90f) }
        for (i in fakes.indices) for (j in i + 1 until fakes.size) {
            assertTrue(Embeddings.cosine(fakes[i], fakes[j]) < 0.3f, "fakes $i and $j too similar")
        }
    }

    @Test
    fun samePersonGetsConsistentFake() {
        // Two photos of one person (ArcFace cosine ~0.7) should map to recognisably
        // the same fake, more alike than the two originals are.
        val e1 = randomUnit(11)
        val e2 = near(e1, 0.7f, 12)
        val f1 = IdentityMixer.target(e1, 5, 0, 80f)
        val f2 = IdentityMixer.target(e2, 5, 0, 80f)
        assertTrue(Embeddings.cosine(f1, f2) > 0.6f, "cos ${Embeddings.cosine(f1, f2)}")
        // And neither fake resembles either original.
        for (f in listOf(f1, f2)) for (e in listOf(e1, e2)) assertTrue(Embeddings.cosine(f, e) < 0.4f)
    }

    @Test
    fun pushAwayCapsSimilarity() {
        val e = randomUnit(21)
        val locked = near(e, 0.6f, 22)
        val pushed = IdentityMixer.pushAway(locked, e, 0.1f)
        assertEquals(0.1f, Embeddings.cosine(pushed, e), 1e-4f)
        assertEquals(1f, Embeddings.norm(pushed), 1e-5f)
        // It moved as little as possible: still closer to the locked identity than a random face is.
        assertTrue(Embeddings.cosine(pushed, locked) > 0.7f)
        // Already far enough: unchanged.
        val far = near(e, -0.05f, 23)
        assertContentEquals(Embeddings.normalised(far), IdentityMixer.pushAway(far, e, 0.1f))
    }

    @Test
    fun candidateSeedsAreDistinct() {
        val seen = HashSet<Long>()
        for (seed in 0L until 50L) for (c in 0 until 16) assertTrue(seen.add(IdentityMixer.candidateSeed(seed, c)))
    }
}
