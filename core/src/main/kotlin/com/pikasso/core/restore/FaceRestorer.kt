package com.pikasso.core.restore

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.ml.Onnx

/** Which restorer the user picked. */
@kotlinx.serialization.Serializable
enum class RestorerKind { CODEFORMER, GFPGAN, GPEN, NONE }

/** Adds back detail to a 512x512 FFHQ-aligned face (RGB 0..255). Swappable. */
interface FaceRestorer {
    val kind: RestorerKind
    /** [fidelity] 0..1: higher keeps closer to the input (only CodeFormer uses it). */
    fun restore(face: FloatImage, fidelity: Float): FloatImage

    /** Like [restore], but at the model's own size, which may be larger than [face]. */
    fun restoreLarge(face: FloatImage, fidelity: Float): FloatImage = restore(face, fidelity)
}

/**
 * CodeFormer, GFPGAN 1.4 and GPEN-BFR-512 share an interface: RGB in [-1, 1],
 * 512x512 in and out. CodeFormer adds a scalar "weight" input, its fidelity.
 */
class OnnxFaceRestorer(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    override val kind: RestorerKind,
) : FaceRestorer {

    private val inputName = session.inputNames.first { it == "input" || session.inputNames.size == 1 }
    private val hasWeight = session.inputNames.contains("weight")
    private val outputName = session.outputNames.first()
    private val size = Onnx.inputShape(session, inputName).let { s -> s[s.size - 1].toInt().takeIf { it > 0 } ?: 512 }

    override fun restore(face: FloatImage, fidelity: Float): FloatImage {
        val img = restoreLarge(face, fidelity)
        return if (size != face.width || size != face.height) ImageOps.resize(img, face.width, face.height) else img
    }

    override fun restoreLarge(face: FloatImage, fidelity: Float): FloatImage {
        val src = if (face.width != size || face.height != size) ImageOps.resize(face, size, size) else face
        val blob = FloatArray(src.data.size) { (src.data[it] / 255f - 0.5f) / 0.5f }
        val inputs = LinkedHashMap<String, ai.onnxruntime.OnnxTensor>()
        inputs[inputName] = Onnx.tensor(env, blob, 1, 3, size.toLong(), size.toLong())
        if (hasWeight) inputs["weight"] = Onnx.scalar(env, session, "weight", fidelity.toDouble().coerceIn(0.0, 1.0))
        val out = Onnx.run(session, inputs, setOf(outputName)).getValue(outputName)
        return FloatImage(size, size, 3, FloatArray(out.size) { ((out[it].coerceIn(-1f, 1f) + 1f) / 2f) * 255f })
    }
}
