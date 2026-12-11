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
enum class FaceSelection { ALL, LARGEST }

/** The "Realism" section. */
@Serializable
data class RealismSettings(
    val restorer: RestorerKind = RestorerKind.CODEFORMER,
    /** 0..1 blend of the restored face over the raw render. */
    val restoreStrength: Float = 0.8f,
    /** 0..1 CodeFormer fidelity: higher stays closer to the render. */
    val fidelity: Float = 0.7f,
    /** 0..1 pull of the new face's colour toward the original skin. */
    val skinToneMatch: Float = 0.8f,
    /** -1..1 shrink or grow the pasted area. */
    val maskSize: Float = 0f,
    /** 0..1 feathering of the mask edge. */
    val edgeSoftness: Float = 0.5f,
    /** 0..1 how much of the photo's own noise to add back. */
    val grain: Float = 1f,
) {
    fun maskConfig(extraGrow: Float = 0f) =
        MaskConfig(size = (maskSize + extraGrow).coerceIn(-1f, 1f), softness = edgeSoftness)
}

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
    val realism: RealismSettings = RealismSettings(),
) {
    init {
        require(difference in 0f..90f) { "difference must be 0..90 degrees" }
    }
}
