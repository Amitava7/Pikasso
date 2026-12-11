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

    /** Photo-to-crop transform for a face box ([scale] times the box, turned upright when [upright]). */
    fun cropFor(box: Box, rollDeg: Float, scale: Double = 1.5, upright: Boolean = kotlin.math.abs(rollDeg) > 10f): Affine {
        val s = cropSize / (max(box.width, box.height) * scale)
        val rot = if (upright) -rollDeg.toDouble() else 0.0
        return Affine.centreCrop(box.cx.toDouble(), box.cy.toDouble(), cropSize, s, rot)
    }

    /**
     * The crops one reading averages: three sizes, as found and (for a tilted
     * head) turned upright. Each is also read mirrored. A single crop of a
     * smiling, tilted or bespectacled face is misread surprisingly often; the
     * average is far steadier.
     */
    fun views(box: Box, rollDeg: Float): List<Affine> {
        val tilts = if (kotlin.math.abs(rollDeg) > 10f) listOf(false, true) else listOf(false)
        return tilts.flatMap { up -> listOf(1.35, 1.5, 1.7).map { cropFor(box, rollDeg, it, up) } }
    }

    /**
     * Shrinking left to the crop warp after anti-aliasing (see
     * [ImageOps.warpFromPixels]). genderage judges age and gender partly from
     * fine texture, which a fully band-limited crop of a big face loses: ages
     * drop by about ten years and beards stop counting.
     */
    val residualShrink: Double get() = 2.0

    fun estimateCrop(crop: FloatImage): Attributes

    /** One reading from several crops of the same face (each also mirrored). */
    fun estimateViews(crops: List<FloatImage>): Attributes

    fun estimate(image: PixelImage, box: Box, rollDeg: Float): Attributes = estimateViews(
        views(box, rollDeg).map { ImageOps.warpFromPixels(image, it, cropSize, cropSize, Border.CONSTANT, maxResidualShrink = residualShrink) },
    )
}

/**
 * InsightFace genderage: a 96x96 crop centred on the box at 1.5x its size, raw
 * RGB (the graph subtracts and scales itself). Output: female score, male
 * score, age / 100. Readings average the male-minus-female score and the age
 * over several crops and their mirror images.
 */
class GenderAgeEstimator(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : AttributeEstimator {

    override val cropSize = SIZE

    override fun estimateCrop(crop: FloatImage): Attributes = estimateViews(listOf(crop))

    override fun estimateViews(crops: List<FloatImage>): Attributes {
        require(crops.isNotEmpty())
        var logit = 0.0
        var age = 0.0
        var n = 0
        for (c in crops) for (img in listOf(c, mirrored(c))) {
            val out = Onnx.runSingle(env, session, img.data, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()))[0]
            logit += out[1] - out[0]
            age += out[2] * 100.0
            n++
        }
        val z = logit / n
        val pMale = (1.0 / (1.0 + kotlin.math.exp(-z))).toFloat()
        return Attributes(if (pMale >= 0.5f) Gender.MALE else Gender.FEMALE, (age / n).toFloat(), pMale)
    }

    private fun mirrored(img: FloatImage): FloatImage {
        val w = img.width
        val out = FloatImage(w, img.height, img.channels)
        for (c in 0 until img.channels) for (y in 0 until img.height) {
            val row = c * img.plane + y * w
            for (x in 0 until w) out.data[row + x] = img.data[row + w - 1 - x]
        }
        return out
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
