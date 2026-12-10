package com.pikasso.core.face

import com.pikasso.core.geometry.Box
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Five landmarks as interleaved (x, y): the eye on the image's left, the eye on
 * the image's right, nose tip, left mouth corner, right mouth corner. Same order
 * as SCRFD and the ArcFace template.
 */
typealias Keypoints5 = FloatArray

/** Head rotation in degrees. Yaw is left/right, pitch up/down, roll in the image plane. */
data class HeadPose(val yaw: Float, val pitch: Float, val roll: Float) {
    val isProfile get() = kotlin.math.abs(yaw) > 60f
    override fun toString() = "yaw=%.0f pitch=%.0f roll=%.0f".format(yaw, pitch, roll)
}

/** What a detector reports for one face. */
data class DetectedFace(
    val box: Box,
    val keypoints: Keypoints5,
    val score: Float,
    val source: String,
    /** Dense landmarks when the detector has them (MediaPipe: 478 points, x/y/z interleaved). */
    val landmarks3d: FloatArray? = null,
    /** Pose straight from the detector, when it estimates one. */
    val pose: HeadPose? = null,
    /** Orientation pass (degrees, multiple of 90) the face was found in. */
    val passRotation: Int = 0,
) {
    /** Roll implied by the eye line, in degrees. Unreliable for profiles. */
    val eyeRoll: Float
        get() = Math.toDegrees(
            atan2((keypoints[3] - keypoints[1]).toDouble(), (keypoints[2] - keypoints[0]).toDouble()),
        ).toFloat()

    val eyeDistance get() = hypot(keypoints[2] - keypoints[0], keypoints[3] - keypoints[1])

    /**
     * Roll implied by the axis from the eyes down to the mouth: still meaningful
     * in profile, where both eye keypoints sit on the one visible eye.
     */
    val axisRoll: Float
        get() {
            val vx = (keypoints[6] + keypoints[8]) / 2 - (keypoints[0] + keypoints[2]) / 2
            val vy = (keypoints[7] + keypoints[9]) / 2 - (keypoints[1] + keypoints[3]) / 2
            return Math.toDegrees(atan2(-vx.toDouble(), vy.toDouble())).toFloat()
        }

    /** Best roll estimate from the keypoints: the eye line when both eyes are visible, else the eye-mouth axis. */
    val roll: Float get() = if (eyeDistance > 0.28f * box.size) eyeRoll else axisRoll
}

enum class Gender { FEMALE, MALE }

data class Attributes(val gender: Gender, val age: Float, val maleProbability: Float)

/** Everything the pipeline learns about one face before replacing it. */
class FaceAnalysis(
    val index: Int,
    val detection: DetectedFace,
    val pose: HeadPose,
    /** 68 landmarks (x, y, z interleaved) in image coordinates. */
    val landmarks68: FloatArray?,
    /** Unit-length ArcFace embedding of the original face. */
    val embedding: FloatArray,
    val attributes: Attributes?,
) {
    val box get() = detection.box
    val keypoints get() = detection.keypoints
}
