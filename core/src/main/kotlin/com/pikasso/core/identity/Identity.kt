package com.pikasso.core.identity

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.face.Attributes
import com.pikasso.core.face.Gender
import com.pikasso.core.face.Keypoints5
import com.pikasso.core.geometry.Affine
import com.pikasso.core.geometry.Box
import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.PixelImage
import com.pikasso.core.ml.Onnx
import kotlin.math.max
import kotlin.math.sqrt

/** Turns a face into a unit-length identity vector. */
interface FaceEmbedder {
    val dimension: Int
    fun embed(image: PixelImage, keypoints: Keypoints5): FloatArray
    fun embedAligned(aligned: FloatImage): FloatArray
}

/** InsightFace ArcFace (w600k_r50): 112x112 aligned crop, (x - 127.5) / 127.5, RGB. */
class ArcFaceEmbedder(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : FaceEmbedder {
    override val dimension = 512

    override fun embed(image: PixelImage, keypoints: Keypoints5): FloatArray {
        val m = FaceTemplates.align(keypoints, FaceTemplates.arcface(SIZE))
        return embedAligned(ImageOps.warpFromPixels(image, m, SIZE, SIZE, Border.CONSTANT))
    }

    override fun embedAligned(aligned: FloatImage): FloatArray {
        require(aligned.width == SIZE && aligned.height == SIZE)
        val blob = FloatArray(aligned.data.size) { (aligned.data[it] - 127.5f) / 127.5f }
        val raw = Onnx.runSingle(env, session, blob, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()))[0]
        return Embeddings.normalised(raw)
    }

    companion object {
        const val SIZE = 112
    }
}

/** Estimates gender and age from a square crop around the face. */
interface AttributeEstimator {
    val cropSize: Int

    /** Photo-to-crop transform for a face box (1.5x the box, turned upright when rolled). */
    fun cropFor(box: Box, rollDeg: Float): Affine {
        val scale = cropSize / (max(box.width, box.height) * 1.5)
        val rot = if (kotlin.math.abs(rollDeg) > 10f) -rollDeg.toDouble() else 0.0
        return Affine.centreCrop(box.cx.toDouble(), box.cy.toDouble(), cropSize, scale, rot)
    }

    /**
     * Shrinking left to the crop warp after anti-aliasing (see
     * [ImageOps.warpFromPixels]). genderage judges age and gender partly from
     * fine texture, which a fully band-limited crop of a big face loses: ages
     * drop by about ten years and beards stop counting.
     */
    val residualShrink: Double get() = 2.0

    fun estimateCrop(crop: FloatImage): Attributes

    fun estimate(image: PixelImage, box: Box, rollDeg: Float): Attributes =
        estimateCrop(ImageOps.warpFromPixels(image, cropFor(box, rollDeg), cropSize, cropSize, Border.CONSTANT, maxResidualShrink = residualShrink))
}

/**
 * InsightFace genderage: a 96x96 crop centred on the box at 1.5x its size, raw
 * RGB (the graph subtracts and scales itself). Output: female score, male
 * score, age / 100. The crop is rotated upright when the head is rolled, which
 * the original implementation does not do but which helps on tilted faces.
 */
class GenderAgeEstimator(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : AttributeEstimator {

    override val cropSize = SIZE

    override fun estimateCrop(crop: FloatImage): Attributes {
        val out = Onnx.runSingle(env, session, crop.data, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()))[0]
        val male = out[1] > out[0]
        val pMale = softmax2(out[0], out[1])
        return Attributes(if (male) Gender.MALE else Gender.FEMALE, out[2] * 100f, pMale)
    }

    private fun softmax2(a: Float, b: Float): Float {
        val m = max(a, b)
        val ea = kotlin.math.exp(a - m)
        val eb = kotlin.math.exp(b - m)
        return eb / (ea + eb)
    }

    companion object {
        const val SIZE = 96
    }
}

object Embeddings {
    fun dot(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size)
        var s = 0.0
        for (i in a.indices) s += a[i].toDouble() * b[i]
        return s.toFloat()
    }

    fun norm(a: FloatArray): Float = sqrt(dot(a, a))

    fun normalised(a: FloatArray): FloatArray {
        val n = norm(a)
        require(n > 1e-12f) { "zero embedding" }
        return FloatArray(a.size) { a[it] / n }
    }

    /** Cosine similarity of two (not necessarily unit) vectors. */
    fun cosine(a: FloatArray, b: FloatArray): Float = dot(a, b) / (norm(a) * norm(b))
}
