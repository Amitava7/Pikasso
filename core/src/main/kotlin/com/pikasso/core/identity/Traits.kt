package com.pikasso.core.identity

/**
 * What a new face must keep from the original: gender (never changed),
 * beard (kept, and the original's own beard is put back where the swap
 * painted over it), glasses (the original frames stay) and age (kept within a
 * few years when "Keep age" is on).
 */
data class Traits(
    val male: Boolean,
    /** genderage's probability that the face is male, 0.5 when unknown. */
    val maleProbability: Float,
    val age: Float?,
    val beard: Boolean,
    /** [FacialHair.Analysis.score], null when the face could not be judged. */
    val beardScore: Float?,
    val glasses: Boolean,
    /** Median L*a*b* of the cheeks and forehead (see [SkinTone]), when enough skin shows. */
    val skin: FloatArray? = null,
) {
    companion object {
        /**
         * Gender from genderage, with a beard settling the uncertain cases: a
         * clearly visible beard outweighs a classifier that is unsure (it is
         * weakest on profiles, low light and small faces), never a confident one.
         */
        fun of(maleProbability: Float?, age: Float?, beard: FacialHair.Analysis?, glasses: Boolean, skin: FloatArray? = null): Traits {
            val p = maleProbability ?: 0.5f
            val beardSeen = beard?.present == true
            val male = p >= 0.5f || (beardSeen && p > 0.25f)
            return Traits(male, p, age, beard = male && beardSeen, beardScore = beard?.score, glasses = glasses, skin = skin)
        }
    }
}
