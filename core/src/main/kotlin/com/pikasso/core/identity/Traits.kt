package com.pikasso.core.identity

import kotlin.math.abs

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
    /**
     * False when the classifier is unsure (neither gender above 75 %) and no
     * beard settles it. The new face must then read about as unsure as the
     * original rather than clearly one gender, so a misread face is not
     * pushed into the other gender.
     */
    val genderCertain: Boolean = true,
) {
    companion object {
        /**
         * Gender from genderage, with an unmistakable beard settling the
         * uncertain cases: it outweighs a classifier that is unsure (it is
         * weakest on profiles, low light and small faces), never a confident one.
         */
        fun of(maleProbability: Float?, age: Float?, beard: FacialHair.Analysis?, glasses: Boolean, skin: FloatArray? = null): Traits {
            val p = maleProbability ?: 0.5f
            val beardSeen = beard?.present == true
            // Only an unmistakable beard may settle an unsure gender call: a shadow under the
            // chin or freckles can pass the (deliberately low) beard threshold.
            val beardStrong = (beard?.score ?: 0f) > FacialHair.STRONG
            val male = p >= 0.5f || (beardStrong && p > 0.25f)
            val certain = abs(p - 0.5f) >= 0.25f || (male && beardStrong)
            return Traits(
                male, p, age, beard = male && beardSeen, beardScore = beard?.score, glasses = glasses, skin = skin,
                genderCertain = maleProbability != null && certain,
            )
        }
    }
}
