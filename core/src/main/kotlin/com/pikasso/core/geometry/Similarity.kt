package com.pikasso.core.geometry

/**
 * Least-squares similarity transforms (rotation, uniform scale, translation)
 * between point sets: the alignment every face model in the pipeline expects.
 */
object Similarity {

    /**
     * Estimates the similarity transform mapping [src] onto [dst], both given as
     * interleaved (x, y) pairs. This is Umeyama's method restricted to 2D.
     *
     * Treating points as complex numbers, the best transform q = z*p + t has
     * z = sum(conj(p') q') / sum(|p'|^2) over the centred points. That is
     * exactly what skimage's SimilarityTransform.estimate (Umeyama with the
     * reflection guard) returns, which is what InsightFace aligns with: the
     * guarded Umeyama scale tr(DS)/var equals |sum(conj(p') q')| / sum|p'|^2 in
     * both the det > 0 and det < 0 cases, and the rotation is the same angle.
     */
    fun estimate(src: FloatArray, dst: FloatArray): Affine {
        require(src.size == dst.size && src.size >= 4 && src.size % 2 == 0) { "need >= 2 point pairs" }
        val n = src.size / 2
        var msx = 0.0; var msy = 0.0; var mdx = 0.0; var mdy = 0.0
        for (i in 0 until n) {
            msx += src[2 * i]; msy += src[2 * i + 1]
            mdx += dst[2 * i]; mdy += dst[2 * i + 1]
        }
        msx /= n; msy /= n; mdx /= n; mdy /= n
        var re = 0.0; var im = 0.0; var norm = 0.0
        for (i in 0 until n) {
            val px = src[2 * i] - msx
            val py = src[2 * i + 1] - msy
            val qx = dst[2 * i] - mdx
            val qy = dst[2 * i + 1] - mdy
            // conj(p) * q
            re += px * qx + py * qy
            im += px * qy - py * qx
            norm += px * px + py * py
        }
        require(norm > 1e-12) { "degenerate source points" }
        val a = re / norm // s*cos
        val b = im / norm // s*sin
        // [a -b; b a] * (p - ms) + md
        val tx = mdx - (a * msx - b * msy)
        val ty = mdy - (b * msx + a * msy)
        return Affine(a, -b, tx, b, a, ty)
    }

    /** Mean distance between mapped [src] points and [dst], in destination units. */
    fun residual(m: Affine, src: FloatArray, dst: FloatArray): Double {
        val mapped = m.mapPoints(src)
        var sum = 0.0
        for (i in 0 until src.size / 2) {
            sum += kotlin.math.hypot((mapped[2 * i] - dst[2 * i]).toDouble(), (mapped[2 * i + 1] - dst[2 * i + 1]).toDouble())
        }
        return sum / (src.size / 2)
    }
}

/** The canonical five-point face layouts the models were trained on. */
object FaceTemplates {
    /** InsightFace's ArcFace layout for a 112x112 crop: eyes, nose tip, mouth corners. */
    val ARCFACE_112 = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f,
    )

    /** FFHQ layout used by CodeFormer, GFPGAN, GPEN, as fractions of the crop size. */
    val FFHQ_UNIT = floatArrayOf(
        0.37691676f, 0.46864664f,
        0.62285697f, 0.46912813f,
        0.50123859f, 0.61331904f,
        0.39308822f, 0.72541100f,
        0.61150205f, 0.72490465f,
    )

    /**
     * InsightFace `estimate_norm`: sizes that are a multiple of 112 scale the
     * template, multiples of 128 scale it by size/128 and shift it right by
     * 8*size/128 (inswapper_128 uses the latter).
     */
    fun arcface(size: Int): FloatArray {
        val (ratio, dx) = when {
            size % 112 == 0 -> size / 112.0 to 0.0
            size % 128 == 0 -> size / 128.0 to 8.0 * size / 128.0
            else -> throw IllegalArgumentException("arcface template needs a multiple of 112 or 128, got $size")
        }
        return FloatArray(10) { i -> (ARCFACE_112[i] * ratio + if (i % 2 == 0) dx else 0.0).toFloat() }
    }

    fun ffhq(size: Int) = FloatArray(10) { FFHQ_UNIT[it] * size }

    /** Transform from image coordinates into an aligned [size] crop for [template]. */
    fun align(keypoints: FloatArray, template: FloatArray): Affine = Similarity.estimate(keypoints, template)
}
