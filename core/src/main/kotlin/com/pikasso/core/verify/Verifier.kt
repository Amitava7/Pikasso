package com.pikasso.core.verify

import com.pikasso.core.detect.DetectOptions
import com.pikasso.core.detect.FaceDetector
import com.pikasso.core.face.FaceAnalysis
import com.pikasso.core.identity.Embeddings
import com.pikasso.core.identity.FaceEmbedder
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.PixelImage
import kotlin.math.max

/** How recognisable a face still is, from its ArcFace similarity to the original. */
enum class Verdict(val label: String) {
    NOT_MATCHED("not matched"),
    BORDERLINE("borderline"),
    RECOGNISABLE("recognisable");

    companion object {
        const val BORDERLINE_FROM = 0.25f
        const val RECOGNISABLE_ABOVE = 0.40f

        fun of(similarity: Float) = when {
            similarity < BORDERLINE_FROM -> NOT_MATCHED
            similarity <= RECOGNISABLE_ABOVE -> BORDERLINE
            else -> RECOGNISABLE
        }
    }
}

data class Verification(
    /** Cosine similarity between the original and the output face (the worse of the measurements). */
    val similarity: Float,
    /** Whether the detector still finds a face there. */
    val redetected: Boolean,
) {
    val verdict get() = Verdict.of(similarity)
}

/** Checks that an anonymised face no longer matches the original. Swappable. */
interface IdentityVerifier {
    fun verify(output: PixelImage, face: FaceAnalysis): Verification
}

/**
 * Re-detects the face in the output near where it was, embeds it with
 * ArcFace and compares with the original embedding. It also embeds the output
 * at the original landmark positions and reports the higher of the two
 * similarities, so a face the detector no longer finds (or finds slightly
 * shifted) is still measured, and the conservative number wins.
 */
class ArcFaceVerifier(
    private val detector: FaceDetector,
    private val embedder: FaceEmbedder,
) : IdentityVerifier {

    override fun verify(output: PixelImage, face: FaceAnalysis): Verification {
        val b = face.box
        val pad = max(b.width, b.height) * 0.9f
        val region = IntRect(
            (b.x1 - pad).toInt(), (b.y1 - pad).toInt(), (b.x2 + pad).toInt() + 1, (b.y2 + pad).toInt() + 1,
        ).intersect(IntRect.ofImage(output))
        val rotations = listOf(0, face.detection.passRotation).distinct()
        val found = detector.detect(
            output,
            DetectOptions(minFaceSize = max(16, (max(b.width, b.height) * 0.4f).toInt()), scoreThreshold = 0.35f, rotations = rotations, tileRotations = rotations, region = region),
        )
        val match = found.maxByOrNull { it.box.iou(b) }?.takeIf { it.box.iou(b) > 0.3f }
        val atOriginal = Embeddings.dot(embedder.embed(output, face.keypoints), face.embedding)
        val atRedetected = match?.let { Embeddings.dot(embedder.embed(output, it.keypoints), face.embedding) }
        val sim = if (atRedetected != null) max(atOriginal, atRedetected) else atOriginal
        return Verification(sim, match != null)
    }
}
