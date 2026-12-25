package com.pikasso.core.pipeline

import com.pikasso.core.composite.MaskConfig
import com.pikasso.core.restore.RestorerKind
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonNames

@Serializable
enum class IdentityMode {
    /** One locked fake identity, stored in the preset, used for every face in every photo. */
    SAME_FAKE,

    /** Each face gets its own fake from the same angle-and-seed recipe. */
    EACH_OWN,
}

@Serializable
enum class FaceSelection {
    ALL,
    LARGEST,

    /** Only faces of the person the preset was set up with (the preset keeps their face). */
    MINE,
}

/**
 * How far a face is changed. STRONG: until face recognition no longer matches
 * it (similarity below 0.25, blurred at 0.30). MEDIUM: below 0.38 (blurred at
 * 0.45). LIGHT: a small, natural change (same look, different features; the
 * person's own beard is always kept), which face recognition will usually
 * still match; blurred only when it barely changed (0.80).
 */
@Serializable
enum class ChangeLevel { LIGHT, MEDIUM, STRONG }

/** The "Realism" section. */
@Serializable
data class RealismSettings(
    val restorer: RestorerKind = RestorerKind.CODEFORMER,
    /** 0..1 blend of the restored face over the raw render. */
    val restoreStrength: Float = 0.8f,
    /** 0..1 CodeFormer fidelity: higher stays closer to the render. */
    val fidelity: Float = 0.7f,
    /**
     * 0..1 second pass that redraws brow hairs, lashes, nostril edges and lip
     * creases, which the first restorer leaves smooth. Needs GPEN installed.
     */
    val fineDetail: Float = 1f,
    /** 0..1 pull of the new face's colour toward the original skin. */
    val skinToneMatch: Float = 0.8f,
    /** -1..1 shrink or grow the pasted area. */
    val maskSize: Float = 0f,
    /** 0..1 feathering of the mask edge. */
    val edgeSoftness: Float = 0.5f,
    /** 0..1 how much skin (pores, fine relief, uneven tone, lip creases) to grow over the smooth new face. */
    val skinTexture: Float = 1f,
    /** 0..1 how much of the photo's own noise to add back. */
    val grain: Float = 1f,
) {
    fun maskConfig(extraGrow: Float = 0f) =
        MaskConfig(size = (maskSize + extraGrow).coerceIn(-1f, 1f), softness = edgeSoftness)
}

/** A blend of two people in the donor bank (by number): [weight] of [first], the rest of [second]. */
@Serializable
data class Look(val first: Int, val second: Int, val weight: Float)

@OptIn(ExperimentalSerializationApi::class)
@Serializable
data class AnonymizeSettings(
    /** "How different", degrees 0..90: the angle between the original and new identity. */
    val difference: Float = 80f,
    val seed: Long = 1L,
    /**
     * Keep the new face within a few years of the original's age. Gender,
     * beard and glasses are always kept. Presets from before this setting
     * stored it as "keepGenderAge".
     */
    @JsonNames("keepGenderAge")
    val keepAge: Boolean = true,
    val identityMode: IdentityMode = IdentityMode.EACH_OWN,
    val faces: FaceSelection = FaceSelection.ALL,
    val change: ChangeLevel = ChangeLevel.STRONG,
    val realism: RealismSettings = RealismSettings(),
    /**
     * One particular synthetic person to turn toward, instead of searching. Used with [ChangeLevel.LIGHT] and
     * [FaceSelection.MINE], where the owner picked the face they want.
     */
    val look: Look? = null,
) {
    init {
        require(difference in 0f..90f) { "difference must be 0..90 degrees" }
    }

    /** Light changes to the owner's own face: whoever they picked is used as is, never swapped for someone else. */
    val ownLook: Boolean get() = change == ChangeLevel.LIGHT && faces == FaceSelection.MINE

    companion object {
        /** The look the app starts with: this person at this angle, the same in every photo. */
        val PICKED_LOOK = Look(80, 75, 0.35117438f)
        const val PICKED_ANGLE = 54f

        fun pickedLook() = AnonymizeSettings(
            difference = PICKED_ANGLE, identityMode = IdentityMode.SAME_FAKE, faces = FaceSelection.MINE,
            change = ChangeLevel.LIGHT, look = PICKED_LOOK,
            // The outline stays the owner's own, so the new face's edge never shows beside it.
            realism = RealismSettings(maskSize = -0.6f, edgeSoftness = 0.8f),
        )
    }
}
