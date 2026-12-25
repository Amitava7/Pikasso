package com.pikasso.core.composite

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.ml.Onnx
import kotlin.math.max
import kotlin.math.roundToInt

/** Per-pixel face-part labels (CelebAMask-HQ classes) for a face crop. */
interface FaceParser {
    fun parse(face: FloatImage): ByteArray

    companion object {
        const val BACKGROUND = 0
        const val SKIN = 1
        const val L_BROW = 2
        const val R_BROW = 3
        const val L_EYE = 4
        const val R_EYE = 5
        const val GLASSES = 6
        const val L_EAR = 7
        const val R_EAR = 8
        const val EARRING = 9
        const val NOSE = 10
        const val MOUTH = 11
        const val U_LIP = 12
        const val L_LIP = 13
        const val NECK = 14
        const val NECKLACE = 15
        const val CLOTH = 16
        const val HAIR = 17
        const val HAT = 18
    }
}

/** Visibility of the face (1) versus anything covering it (0): hands, masks, objects. */
interface Occluder {
    fun visibility(face: FloatImage): FloatImage
}

/** BiSeNet face parser: 512x512, ImageNet normalisation, 19 classes. */
class BiSeNetParser(private val env: OrtEnvironment, private val session: OrtSession) : FaceParser {
    private val inputName = session.inputNames.first()
    private val outputName = session.outputNames.first()

    override fun parse(face: FloatImage): ByteArray {
        val src = if (face.width != SIZE || face.height != SIZE) ImageOps.resize(face, SIZE, SIZE) else face
        val p = src.plane
        val blob = FloatArray(3 * p)
        for (c in 0 until 3) for (i in 0 until p) blob[c * p + i] = (src.data[c * p + i] / 255f - MEAN[c]) / STD[c]
        val logits = Onnx.run(session, mapOf(inputName to Onnx.tensor(env, blob, 1, 3, SIZE.toLong(), SIZE.toLong())), setOf(outputName))
            .getValue(outputName)
        val classes = logits.size / p
        val labels = ByteArray(p)
        for (i in 0 until p) {
            var best = 0
            var bestV = logits[i]
            for (c in 1 until classes) {
                val v = logits[c * p + i]
                if (v > bestV) { bestV = v; best = c }
            }
            labels[i] = best.toByte()
        }
        if (face.width == SIZE && face.height == SIZE) return labels
        // Nearest-neighbour back to the requested size.
        val out = ByteArray(face.width * face.height)
        for (y in 0 until face.height) for (x in 0 until face.width) {
            val sx = (x * SIZE / face.width).coerceIn(0, SIZE - 1)
            val sy = (y * SIZE / face.height).coerceIn(0, SIZE - 1)
            out[y * face.width + x] = labels[sy * SIZE + sx]
        }
        return out
    }

    companion object {
        const val SIZE = 512
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }
}

/** DeepFaceLab-style XSeg occluder: 256x256 NHWC, BGR in 0..1, output 1 where the face shows. */
class XSegOccluder(private val env: OrtEnvironment, private val session: OrtSession) : Occluder {
    private val inputName = session.inputNames.first()

    override fun visibility(face: FloatImage): FloatImage {
        val src = ImageOps.resize(face, SIZE, SIZE)
        val p = src.plane
        val blob = FloatArray(p * 3)
        for (i in 0 until p) {
            blob[i * 3] = src.data[2 * p + i] / 255f // B
            blob[i * 3 + 1] = src.data[p + i] / 255f // G
            blob[i * 3 + 2] = src.data[i] / 255f // R
        }
        val out = Onnx.runSingle(env, session, blob, longArrayOf(1, SIZE.toLong(), SIZE.toLong(), 3))[0]
        val m = FloatImage(SIZE, SIZE, 1, FloatArray(p) { out[it].coerceIn(0f, 1f) })
        return ImageOps.resize(m, face.width, face.height)
    }

    companion object {
        const val SIZE = 256
    }
}

/** User-facing mask controls, from the "Realism" section. */
data class MaskConfig(
    /** -1..1: shrink or grow the pasted area (up to ~16 px at 512). */
    val size: Float = 0f,
    /** 0..1: feather width of the mask edge. */
    val softness: Float = 0.5f,
    /**
     * Keep the original glasses frames over the new face. The lenses still
     * show the new eyes; sunglasses are kept whole.
     */
    val keepGlassesFrames: Boolean = true,
)

/**
 * The soft paste mask for one face, plus the skin mask colour matching uses
 * and, when the face wears glasses, the soft mask of their frames (already
 * cut out of [alpha]).
 */
class FaceMask(
    val alpha: FloatImage,
    val skin: FloatImage,
    val labels: ByteArray?,
    val frames: FloatImage? = null,
    /** The occluder's verdict, 1 where the face shows (null without an occluder). */
    val visibility: FloatImage? = null,
) {
    val glasses: Boolean get() = frames != null
}

/**
 * Builds the paste mask in a face's work space from the original pixels:
 * face-part parsing keeps hair, ears and neck original; the occluder keeps
 * hands and objects in front of the face original; then the edge is grown or
 * shrunk and feathered, and the glasses frames are cut back out so the
 * original frames stay on the new face.
 */
class FaceMasker(private val parser: FaceParser?, private val occluder: Occluder?) {

    /** Face-part labels of any work-space image, or null without a parser. */
    fun parse(face: FloatImage): ByteArray? = parser?.parse(face)

    /**
     * [eyes] are the two eye centres in work-space pixels (x0, y0, x1, y1);
     * aligned work spaces default to the FFHQ template's. They keep the
     * glasses' frames from ever reaching the eyes.
     */
    fun build(
        original: FloatImage, coverage: FloatImage, config: MaskConfig, aligned: Boolean,
        eyes: FloatArray? = null,
        /** The parser's labels for [original] when the caller already has them. */
        labels: ByteArray? = null,
    ): FaceMask {
        val w = original.width
        val h = original.height
        val p = w * h
        val labels = labels?.takeIf { it.size == p } ?: parser?.parse(original)
        val region = FloatImage(w, h, 1)
        val skin = FloatImage(w, h, 1)
        if (labels != null) {
            for (i in 0 until p) {
                val l = labels[i].toInt()
                // Glasses count as face: the lenses get the new eyes, the frames are put back below.
                region.data[i] = if (l in FACE_CLASSES || l == FaceParser.GLASSES) 1f else 0f
                skin.data[i] = if (l == FaceParser.SKIN || l == FaceParser.NOSE) 1f else 0f
            }
        } else {
            // No parser: an ellipse over the face area of the crop.
            ellipse(region, aligned)
            ellipse(skin, aligned)
        }
        // FaceFusion's smoothing: blur, keep the inner half, rescale. Removes speckle.
        var mask = smooth(region, w)
        val visibility = occluder?.let { occ -> smooth(occ.visibility(original), w) }
        visibility?.let { vis -> for (i in 0 until p) mask.data[i] = minOf(mask.data[i], vis.data[i]) }
        val grow = (config.size * w / 32f).roundToInt()
        if (grow > 0) mask = ImageOps.dilate(mask, grow) else if (grow < 0) mask = ImageOps.erode(mask, -grow)
        val sigma = (1.5f + config.softness * 10f) * w / 512f
        mask = ImageOps.gaussianBlur(mask, sigma)
        for (i in 0 until p) mask.data[i] = minOf(mask.data[i].coerceIn(0f, 1f), coverage.data[i])
        val frames = if (config.keepGlassesFrames && labels != null) {
            GlassesFrames.mask(original, labels, eyes ?: if (aligned) templateEyes(w) else null)
        } else null
        if (frames != null) for (i in 0 until p) mask.data[i] *= 1f - frames.data[i]
        return FaceMask(mask, skin, labels, frames, visibility)
    }

    private fun templateEyes(size: Int): FloatArray {
        val t = com.pikasso.core.geometry.FaceTemplates.ffhq(size)
        return floatArrayOf(t[0], t[1], t[2], t[3])
    }

    private fun smooth(m: FloatImage, size: Int): FloatImage {
        val b = ImageOps.gaussianBlur(m, 5f * size / 512f)
        for (i in b.data.indices) b.data[i] = ((b.data[i].coerceIn(0.5f, 1f)) - 0.5f) * 2f
        return b
    }

    private fun ellipse(m: FloatImage, aligned: Boolean) {
        val w = m.width
        val h = m.height
        val cx = w * 0.5f
        val cy = h * if (aligned) 0.56f else 0.5f
        val rx = w * if (aligned) 0.27f else 0.30f
        val ry = h * if (aligned) 0.36f else 0.36f
        for (y in 0 until h) for (x in 0 until w) {
            val dx = (x - cx) / rx
            val dy = (y - cy) / ry
            m.data[y * w + x] = if (dx * dx + dy * dy <= 1f) 1f else 0f
        }
    }

    companion object {
        val FACE_CLASSES = setOf(
            FaceParser.SKIN, FaceParser.L_BROW, FaceParser.R_BROW, FaceParser.L_EYE, FaceParser.R_EYE,
            FaceParser.NOSE, FaceParser.MOUTH, FaceParser.U_LIP, FaceParser.L_LIP,
        )

        fun count(m: FloatImage, threshold: Float = 0.5f) = m.data.count { it > threshold }

        fun maxOf(a: Float, b: Float) = max(a, b)
    }
}
