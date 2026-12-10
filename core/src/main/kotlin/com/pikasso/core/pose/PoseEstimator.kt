package com.pikasso.core.pose

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.face.DetectedFace
import com.pikasso.core.face.HeadPose
import com.pikasso.core.geometry.Affine
import com.pikasso.core.image.Border
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.PixelImage
import com.pikasso.core.ml.Onnx
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

data class PoseResult(val pose: HeadPose, val landmarks68: FloatArray?)

/** Estimates yaw, pitch and roll for a detected face. */
interface PoseEstimator {
    fun estimate(image: PixelImage, face: DetectedFace): PoseResult
}

/**
 * InsightFace 1k3d68: 68 landmarks in 3D, then a least-squares affine camera
 * against the mean face shape gives the rotation. The crop is rotated upright
 * first (using the eye line, or the detection pass for profiles where the eye
 * line means nothing) and the estimate refined once if that guess was far off,
 * so heads rolled past 45 degrees still get sensible landmarks.
 */
class Landmark3dPoseEstimator(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : PoseEstimator {

    private val inputName = session.inputNames.first()

    override fun estimate(image: PixelImage, face: DetectedFace): PoseResult {
        var roll = initialRoll(face)
        var result = run(image, face, roll)
        val predicted = result.pose.roll
        if (angleDiff(predicted, roll) > 20f) {
            roll = predicted
            result = run(image, face, roll)
        }
        return result
    }

    private fun run(image: PixelImage, face: DetectedFace, rollDeg: Float): PoseResult {
        val b = face.box
        val scale = SIZE / (max(b.width, b.height) * 1.5)
        // InsightFace face_align.transform with rotation -roll so the face is upright.
        val m = Affine.centreCrop(b.cx.toDouble(), b.cy.toDouble(), SIZE, scale, -rollDeg.toDouble())
        val crop = ImageOps.warpFromPixels(image, m, SIZE, SIZE, Border.CONSTANT)
        // 1k3d68 normalises inside the graph (bn_data): feed raw RGB 0..255.
        val out = Onnx.runSingle(env, session, crop.data, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()))[0]
        val total = out.size / 3
        val start = total - 68
        val inv = m.inverse()
        val zScale = inv.scale
        val pts = FloatArray(68 * 3)
        for (i in 0 until 68) {
            val x = (out[(start + i) * 3] + 1f) * (SIZE / 2)
            val y = (out[(start + i) * 3 + 1] + 1f) * (SIZE / 2)
            val z = out[(start + i) * 3 + 2] * (SIZE / 2)
            pts[i * 3] = inv.mapX(x.toDouble(), y.toDouble()).toFloat()
            pts[i * 3 + 1] = inv.mapY(x.toDouble(), y.toDouble()).toFloat()
            pts[i * 3 + 2] = (z * zScale).toFloat()
        }
        return PoseResult(poseFromLandmarks(pts), pts)
    }

    companion object {
        private const val SIZE = 192

        fun initialRoll(face: DetectedFace): Float = face.roll

        /**
         * InsightFace transform.estimate_affine_matrix_3d23d + P2sRt + matrix2angle:
         * returns (yaw, pitch, roll) in degrees.
         */
        fun poseFromLandmarks(pts: FloatArray): HeadPose {
            val x = MeanShape68.POINTS
            // Normal equations for P^T = (X^T X)^-1 X^T Y with X = [mean | 1] (68x4), Y = pts (68x3).
            val xtx = Array(4) { DoubleArray(4) }
            val xty = Array(4) { DoubleArray(3) }
            for (i in 0 until 68) {
                val row = doubleArrayOf(x[i * 3].toDouble(), x[i * 3 + 1].toDouble(), x[i * 3 + 2].toDouble(), 1.0)
                for (r in 0 until 4) {
                    for (c in 0 until 4) xtx[r][c] += row[r] * row[c]
                    for (c in 0 until 3) xty[r][c] += row[r] * pts[i * 3 + c]
                }
            }
            val pt = solve4(xtx, xty) // 4x3 = P^T
            val r1 = doubleArrayOf(pt[0][0], pt[1][0], pt[2][0])
            val r2 = doubleArrayOf(pt[0][1], pt[1][1], pt[2][1])
            normalise(r1); normalise(r2)
            val r3 = doubleArrayOf(
                r1[1] * r2[2] - r1[2] * r2[1],
                r1[2] * r2[0] - r1[0] * r2[2],
                r1[0] * r2[1] - r1[1] * r2[0],
            )
            // matrix2angle with R rows r1, r2, r3
            val sy = sqrt(r1[0] * r1[0] + r2[0] * r2[0])
            val pitch: Double
            val yaw: Double
            val roll: Double
            if (sy > 1e-6) {
                pitch = atan2(r3[1], r3[2])
                yaw = atan2(-r3[0], sy)
                roll = atan2(r2[0], r1[0])
            } else {
                pitch = atan2(-r2[2], r2[1])
                yaw = atan2(-r3[0], sy)
                roll = 0.0
            }
            return HeadPose(
                yaw = Math.toDegrees(yaw).toFloat(),
                pitch = Math.toDegrees(pitch).toFloat(),
                roll = Math.toDegrees(roll).toFloat(),
            )
        }

        private fun normalise(v: DoubleArray) {
            val n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            if (n > 0) for (i in v.indices) v[i] /= n
        }

        /** Solves A X = B for a 4x4 A by Gauss-Jordan with partial pivoting. */
        internal fun solve4(a: Array<DoubleArray>, b: Array<DoubleArray>): Array<DoubleArray> {
            val n = 4
            val m = Array(n) { r -> DoubleArray(n + b[0].size) { c -> if (c < n) a[r][c] else b[r][c - n] } }
            for (col in 0 until n) {
                var piv = col
                for (r in col + 1 until n) if (abs(m[r][col]) > abs(m[piv][col])) piv = r
                val tmp = m[col]; m[col] = m[piv]; m[piv] = tmp
                val d = m[col][col]
                require(abs(d) > 1e-12) { "singular system" }
                for (c in m[col].indices) m[col][c] /= d
                for (r in 0 until n) if (r != col) {
                    val f = m[r][col]
                    if (f != 0.0) for (c in m[r].indices) m[r][c] -= f * m[col][c]
                }
            }
            return Array(n) { r -> DoubleArray(b[0].size) { c -> m[r][n + c] } }
        }

        fun normaliseAngle(deg: Float): Float {
            var a = deg % 360f
            if (a > 180f) a -= 360f
            if (a <= -180f) a += 360f
            return a
        }

        fun angleDiff(a: Float, b: Float) = abs(normaliseAngle(a - b))
    }
}

/**
 * Rough pose from the five keypoints alone, used when the landmark model is not
 * installed: yaw from how far the nose sits from the eye midline, pitch from the
 * nose height between eyes and mouth.
 */
class KeypointPoseEstimator : PoseEstimator {
    override fun estimate(image: PixelImage, face: DetectedFace): PoseResult {
        val k = face.keypoints
        val roll = Landmark3dPoseEstimator.initialRoll(face)
        val m = Affine.rotate(Math.toRadians(-roll.toDouble()))
        val p = m.mapPoints(k)
        val eyeMidX = (p[0] + p[2]) / 2
        val eyeMidY = (p[1] + p[3]) / 2
        val mouthMidY = (p[7] + p[9]) / 2
        val eyeSpan = hypot(p[2] - p[0], p[3] - p[1]).coerceAtLeast(1f)
        val faceH = (mouthMidY - eyeMidY).coerceAtLeast(1f)
        val yawRatio = ((p[4] - eyeMidX) / (faceH * 0.9f)).coerceIn(-1f, 1f)
        val yaw = Math.toDegrees(kotlin.math.asin(yawRatio.toDouble())).toFloat()
        val narrow = eyeSpan < 0.45f * faceH
        val pitchRatio = ((p[5] - eyeMidY) / faceH - 0.5f) * 2f
        val pitch = (-pitchRatio * 45f).coerceIn(-60f, 60f)
        val y = if (narrow && abs(yaw) < 60f) 75f * kotlin.math.sign(yaw.takeIf { it != 0f } ?: 1f) else yaw
        return PoseResult(HeadPose(y, pitch, roll), null)
    }
}
