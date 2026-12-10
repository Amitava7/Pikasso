package com.pikasso.core.identity

import kotlin.math.cos
import kotlin.math.sin

/**
 * Builds the new identity for a face by rotating its ArcFace embedding.
 *
 * The rotation happens in the plane spanned by the original embedding e and a
 * seeded direction d: the direction is re-orthogonalised against e
 * (u = d - (d.e) e, normalised) and the target is t = cos(theta) e + sin(theta) u,
 * so t is unit length and exactly theta away from e.
 *
 * The direction comes from a seeded random 512x512 Gaussian matrix applied to e
 * itself (d = A e). That has two useful properties a single random vector does
 * not: different people in one photo get different fakes (with one shared d,
 * every face rotated by 90 degrees would land on the same identity, a room full
 * of clones), and the same person photographed twice gets nearly the same fake,
 * because A is linear and their embeddings are close.
 */
object IdentityMixer {

    const val DIM = 512

    /** Seeded direction for candidate [candidate]; deterministic on every platform. */
    fun direction(original: FloatArray, seed: Long, candidate: Int): FloatArray {
        val n = original.size
        val rng = Prng(candidateSeed(seed, candidate))
        val out = FloatArray(n)
        for (i in 0 until n) {
            var s = 0.0
            for (j in 0 until n) s += rng.nextGaussian() * original[j]
            out[i] = s.toFloat()
        }
        return out
    }

    /** Rotates unit vector [original] by [thetaDeg] towards [direction]. */
    fun rotateAway(original: FloatArray, direction: FloatArray, thetaDeg: Float): FloatArray {
        val e = Embeddings.normalised(original)
        val proj = Embeddings.dot(direction, e)
        val u = FloatArray(e.size) { direction[it] - proj * e[it] }
        // Gram-Schmidt twice ("twice is enough") for numerical orthogonality.
        val proj2 = Embeddings.dot(u, e)
        for (i in u.indices) u[i] -= proj2 * e[i]
        val un = Embeddings.normalised(u)
        val th = Math.toRadians(thetaDeg.toDouble())
        val c = cos(th).toFloat()
        val s = sin(th).toFloat()
        return Embeddings.normalised(FloatArray(e.size) { c * e[it] + s * un[it] })
    }

    fun target(original: FloatArray, seed: Long, candidate: Int, thetaDeg: Float): FloatArray =
        rotateAway(original, direction(original, seed, candidate), thetaDeg)

    /**
     * For a locked "same fake person" identity applied to someone new: if the
     * locked target happens to resemble this face (cosine above [maxCos]), slide
     * it away from the face's own embedding just far enough, keeping as much of
     * the locked identity as possible.
     */
    fun pushAway(target: FloatArray, original: FloatArray, maxCos: Float): FloatArray {
        val e = Embeddings.normalised(original)
        val t = Embeddings.normalised(target)
        val c = Embeddings.dot(t, e)
        if (c <= maxCos) return t
        // Write t = c e + s u (u orthogonal to e), then rotate within that plane to cosine maxCos.
        val u = FloatArray(t.size) { t[it] - c * e[it] }
        val un = if (Embeddings.norm(u) < 1e-6f) Embeddings.normalised(direction(e, 0x5eed, 99)) else Embeddings.normalised(u)
        val newC = maxCos
        val newS = kotlin.math.sqrt((1f - newC * newC).coerceAtLeast(0f))
        return Embeddings.normalised(FloatArray(t.size) { newC * e[it] + newS * un[it] })
    }

    /** Angle in degrees between two vectors. */
    fun angleDeg(a: FloatArray, b: FloatArray): Float =
        Math.toDegrees(kotlin.math.acos(Embeddings.cosine(a, b).toDouble().coerceIn(-1.0, 1.0))).toFloat()

    fun candidateSeed(seed: Long, candidate: Int): Long {
        var z = seed + (candidate.toLong() + 1) * -0x61c8864680b583ebL
        z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L
        z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L
        return z xor (z ushr 31)
    }
}

/**
 * xoshiro256** seeded through SplitMix64, with Box-Muller Gaussians computed
 * with StrictMath so the same seed gives bit-identical directions on a phone
 * and on a desktop JVM.
 */
class Prng(seed: Long) {
    private var s0: Long
    private var s1: Long
    private var s2: Long
    private var s3: Long
    private var spare = 0.0
    private var hasSpare = false

    init {
        var x = seed
        fun splitmix(): Long {
            x += -0x61c8864680b583ebL
            var z = x
            z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L
            z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L
            return z xor (z ushr 31)
        }
        s0 = splitmix(); s1 = splitmix(); s2 = splitmix(); s3 = splitmix()
    }

    fun nextLong(): Long {
        val result = java.lang.Long.rotateLeft(s1 * 5, 7) * 9
        val t = s1 shl 17
        s2 = s2 xor s0
        s3 = s3 xor s1
        s1 = s1 xor s2
        s0 = s0 xor s3
        s2 = s2 xor t
        s3 = java.lang.Long.rotateLeft(s3, 45)
        return result
    }

    /** Uniform in [0, 1). */
    fun nextDouble(): Double = (nextLong() ushr 11) * (1.0 / (1L shl 53))

    fun nextGaussian(): Double {
        if (hasSpare) {
            hasSpare = false
            return spare
        }
        var u1: Double
        do { u1 = nextDouble() } while (u1 <= 1e-300)
        val u2 = nextDouble()
        val r = StrictMath.sqrt(-2.0 * StrictMath.log(u1))
        val a = 2.0 * Math.PI * u2
        spare = r * StrictMath.sin(a)
        hasSpare = true
        return r * StrictMath.cos(a)
    }
}
