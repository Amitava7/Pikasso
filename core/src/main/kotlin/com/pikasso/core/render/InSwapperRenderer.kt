package com.pikasso.core.render

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.face.FaceAnalysis
import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.ml.Onnx
import com.pikasso.core.ml.OnnxInitializers
import java.io.File
import kotlin.math.abs
import kotlin.math.max

/**
 * InsightFace inswapper_128. The face is aligned to the ArcFace layout at
 * 128x128 (InsightFace norm_crop2), the target embedding is mapped through the
 * model's emap matrix into its latent space and renormalised, and the network
 * redraws the face with that identity while keeping pose, expression and light.
 */
class InSwapperRenderer(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val emap: FloatArray,
    private val maxYaw: Float = 60f,
    private val maxPitch: Float = 40f,
    /**
     * Swapper passes: feeding the result back in moves it further toward the
     * new identity (about 0.04 less similarity to the original), at the cost
     * of one more small inference.
     */
    private val passes: Int = 2,
) : FaceRenderer {

    override val id = "inswapper_128"

    init {
        require(emap.size == DIM * DIM) { "emap must be ${DIM}x$DIM" }
    }

    private val targetName = session.inputNames.first { it == "target" }
    private val sourceName = session.inputNames.first { it == "source" }

    override fun accepts(face: FaceAnalysis) = abs(face.pose.yaw) <= maxYaw && abs(face.pose.pitch) <= maxPitch

    /** Latent the swapper consumes: (target . emap), unit length. */
    fun latent(target: FloatArray): FloatArray {
        val out = FloatArray(DIM)
        for (i in 0 until DIM) {
            val t = target[i]
            if (t == 0f) continue
            val row = i * DIM
            for (j in 0 until DIM) out[j] += t * emap[row + j]
        }
        var n = 0.0
        for (v in out) n += v.toDouble() * v
        val inv = (1.0 / kotlin.math.sqrt(n)).toFloat()
        for (j in out.indices) out[j] *= inv
        return out
    }

    /** Runs the swapper on an aligned 128 crop (RGB 0..255) and returns the new crop. */
    fun swapAligned(crop: FloatImage, target: FloatArray): FloatImage {
        val blob = FloatArray(crop.data.size) { crop.data[it] / 255f }
        val out = Onnx.run(
            session,
            mapOf(
                targetName to Onnx.tensor(env, blob, 1, 3, SIZE.toLong(), SIZE.toLong()),
                sourceName to Onnx.tensor(env, latent(target), 1, DIM.toLong()),
            ),
        ).values.first()
        return FloatImage(SIZE, SIZE, 3, FloatArray(out.size) { (out[it] * 255f).coerceIn(0f, 255f) })
    }

    override fun render(request: RenderRequest): RenderedFace {
        val m128 = FaceTemplates.align(request.face.keypoints, FaceTemplates.arcface(SIZE))
        val crop = ImageOps.warpFromPixels(request.image, m128, SIZE, SIZE, Border.CONSTANT)
        var swapped = swapAligned(crop, request.target)
        repeat(passes - 1) { swapped = swapAligned(swapped, request.target) }
        val space = WorkSpace.ffhq(request.face)
        val base = space.read(request.image)
        val cropToWork = space.toWork.after(m128.inverse())
        val up = ImageOps.warpAffine(swapped, cropToWork, space.size, space.size, Border.REPLICATE, 0f, com.pikasso.core.image.Interp.BICUBIC)
        val coverage = ImageOps.warpAffine(BOX_MASK, cropToWork, space.size, space.size, Border.CONSTANT, 0f)
        base.blendFrom(up.clamp(0f, 255f), coverage)
        return RenderedFace(space, base, coverage, id, alignedBefore = crop, alignedAfter = swapped)
    }

    companion object {
        const val SIZE = 128
        const val DIM = 512

        /** FaceFusion's static box mask for a 128 crop (blur 0.3, no padding). */
        val BOX_MASK: FloatImage by lazy { boxMask(SIZE, 0.3f) }

        fun boxMask(size: Int, blur: Float): FloatImage {
            val blurAmount = (size * 0.5f * blur).toInt()
            val area = max(blurAmount / 2, 1)
            val m = FloatImage.mask(size, size, 1f)
            for (y in 0 until size) for (x in 0 until size) {
                if (x < area || y < area || x >= size - area || y >= size - area) m.data[y * size + x] = 0f
            }
            return if (blurAmount > 0) ImageOps.gaussianBlur(m, blurAmount * 0.25f) else m
        }

        /** The emap matrix stored as the model's last initializer. */
        fun loadEmap(modelFile: File): FloatArray {
            val t = OnnxInitializers.readLast(modelFile)
            require(t.dims.contentEquals(longArrayOf(DIM.toLong(), DIM.toLong()))) {
                "unexpected emap '${t.name}' with dims ${t.dims.joinToString("x")}"
            }
            return t.floats
        }
    }
}
