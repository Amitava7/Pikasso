package com.pikasso.core.identity

import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Identity embeddings of people who do not exist: ArcFace embeddings of
 * synthetic portraits (tools/make_donor_bank.py), with the gender, beard and
 * age each portrait was made with. No picture ships, only the vectors.
 *
 * They are the directions new identities are rotated toward. A random
 * direction carries no gender, age or ethnicity, so rotating 80 degrees toward
 * one shrinks those parts of the original embedding to cos(80) = 17 % and the
 * swapper fills the gap with its own average face: a bearded man can come out
 * as a woman, a child or someone of another ethnicity. The synthetic people
 * nearest to the original in ArcFace space share its gender, beard and roughly
 * its age and ethnicity, and rotating toward them keeps all of that while
 * replacing who the person is.
 */
class DonorBank(val donors: List<Donor>) {

    class Donor(
        val id: Int,
        val embedding: FloatArray,
        val male: Boolean,
        val beard: Boolean,
        val age: Int,
        /** Skin tone (median cheek and forehead L*a*b*, see [SkinTone]); null in version 1 banks. */
        val skin: FloatArray? = null,
    )

    val size get() = donors.size

    /**
     * The donors for a face, closest first: those of the face's gender and, for
     * men, with a beard exactly when [beard] says so (beard is relaxed only if
     * no such donor exists; gender never is). Closest means the same skin tone
     * and age when those are known: in ArcFace space strangers are all about
     * equally far apart, so the embedding itself says little about who looks
     * alike, and it only breaks ties. [exclude] holds donors other faces in
     * the same photo already use, skipped while enough others remain, so two
     * people in one photo do not turn into twins.
     */
    fun nearest(
        original: FloatArray, male: Boolean, beard: Boolean, count: Int, exclude: Set<Int> = emptySet(),
        skin: FloatArray? = null, age: Float? = null,
    ): List<Donor> {
        val sameGender = donors.filter { it.male == male }
        if (sameGender.isEmpty()) return emptyList()
        val matching = if (male) sameGender.filter { it.beard == beard }.ifEmpty { sameGender } else sameGender
        val fresh = matching.filter { it.id !in exclude }
        val pool = if (fresh.size >= minOf(count, matching.size)) fresh else matching
        return pool.sortedBy { d ->
            val tone = if (skin != null && d.skin != null) SkinTone.distance(skin, d.skin) else 0f
            val years = if (age != null) kotlin.math.abs(d.age - age) / 12f else 0f
            tone + years - 0.5f * Embeddings.dot(d.embedding, original)
        }.take(count)
    }

    companion object {
        private const val MAGIC = 0x4e444b50 // "PKDN" read little-endian
        const val RESOURCE = "donors.bin"

        fun read(input: InputStream): DonorBank {
            val bytes = DataInputStream(input).readAllBytes()
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(bytes.size >= 16 && buf.getInt(0) == MAGIC) { "not a Pikasso donor bank" }
            buf.position(4)
            val version = buf.int
            require(version == 1 || version == 2) { "unsupported donor bank version $version" }
            val count = buf.int
            val dim = buf.int
            require(count >= 0 && dim == IdentityMixer.DIM) { "donor bank has dimension $dim" }
            val skinBytes = if (version >= 2) 12 else 0
            require(buf.remaining() == count * (4 + skinBytes + dim * 4)) { "donor bank size does not match its header" }
            val donors = ArrayList<Donor>(count)
            repeat(count) { id ->
                val flags = buf.get().toInt() and 0xff
                val age = buf.get().toInt() and 0xff
                buf.short // reserved
                val skin = if (version >= 2) FloatArray(3) { buf.float } else null
                val e = FloatArray(dim)
                buf.asFloatBuffer().get(e)
                buf.position(buf.position() + dim * 4)
                require(e.all { it.isFinite() }) { "donor $id has invalid numbers" }
                donors += Donor(id, Embeddings.normalised(e), male = flags and 1 != 0, beard = flags and 2 != 0, age = age, skin = skin)
            }
            return DonorBank(donors)
        }

        /** The bank that ships inside the core library, or null when it is missing. */
        fun bundled(): DonorBank? = DonorBank::class.java.getResourceAsStream(RESOURCE)?.use { read(it) }
    }
}

/**
 * Seeded directions for new identities, toward synthetic donors. Candidate k
 * is the k-th of the face's [pool] nearest donors in an order fixed by the
 * seed and each donor's id (not by rank, so the same person photographed
 * twice, whose nearest donors mostly coincide, gets the same first choice);
 * past the pool come seeded blends of two of them, which are new synthetic
 * people with the same traits.
 */
class DonorDirections(private val bank: DonorBank, private val pool: Int = 8) {

    class Direction(val vector: FloatArray, val donorIds: List<Int>)

    fun direction(
        original: FloatArray, male: Boolean, beard: Boolean, seed: Long, candidate: Int, exclude: Set<Int>,
        skin: FloatArray? = null, age: Float? = null,
    ): Direction? {
        val near = bank.nearest(original, male, beard, pool, exclude, skin, age)
        if (near.isEmpty()) return null
        val order = near.sortedBy { IdentityMixer.candidateSeed(seed, it.id) }
        if (candidate < order.size) return Direction(order[candidate].embedding, listOf(order[candidate].id))
        if (order.size < 2) return Direction(order[0].embedding, listOf(order[0].id))
        val rng = Prng(IdentityMixer.candidateSeed(seed xor 0x6d697865L, candidate))
        val a = (rng.nextDouble() * order.size).toInt().coerceIn(0, order.size - 1)
        var b = (rng.nextDouble() * (order.size - 1)).toInt().coerceIn(0, order.size - 2)
        if (b >= a) b++
        val w = 0.35f + 0.3f * rng.nextDouble().toFloat()
        val ea = order[a].embedding
        val eb = order[b].embedding
        return Direction(Embeddings.normalised(FloatArray(ea.size) { w * ea[it] + (1f - w) * eb[it] }), listOf(order[a].id, order[b].id))
    }
}
