package com.pikasso.core.pose

import kotlin.math.cos
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals

class PoseMathTest {

    /** Rotates, scales and shifts the mean shape like a camera would see a head (R = Rz Ry Rx). */
    private fun project(yaw: Double, pitch: Double, roll: Double, scale: Double = 100.0, noise: Double = 0.0): FloatArray {
        val (x, y, z) = Triple(Math.toRadians(pitch), Math.toRadians(yaw), Math.toRadians(roll))
        val rx = arrayOf(doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, cos(x), -sin(x)), doubleArrayOf(0.0, sin(x), cos(x)))
        val ry = arrayOf(doubleArrayOf(cos(y), 0.0, sin(y)), doubleArrayOf(0.0, 1.0, 0.0), doubleArrayOf(-sin(y), 0.0, cos(y)))
        val rz = arrayOf(doubleArrayOf(cos(z), -sin(z), 0.0), doubleArrayOf(sin(z), cos(z), 0.0), doubleArrayOf(0.0, 0.0, 1.0))
        fun mul(a: Array<DoubleArray>, b: Array<DoubleArray>) = Array(3) { i -> DoubleArray(3) { j -> (0 until 3).sumOf { a[i][it] * b[it][j] } } }
        val r = mul(rz, mul(ry, rx))
        val m = MeanShape68.POINTS
        val rng = java.util.Random(3)
        return FloatArray(68 * 3) { k ->
            val i = k / 3
            val c = k % 3
            val v = (0 until 3).sumOf { r[c][it] * m[i * 3 + it] } * scale + doubleArrayOf(200.0, 150.0, 0.0)[c]
            (v + noise * rng.nextGaussian()).toFloat()
        }
    }

    @Test
    fun recoversKnownAngles() {
        val cases = listOf(
            Triple(0.0, 0.0, 0.0), Triple(30.0, 0.0, 0.0), Triple(-45.0, 10.0, 5.0),
            Triple(70.0, -20.0, 15.0), Triple(-85.0, 5.0, -10.0), Triple(10.0, 35.0, 40.0), Triple(0.0, -30.0, -60.0),
        )
        for ((yaw, pitch, roll) in cases) {
            val p = Landmark3dPoseEstimator.poseFromLandmarks(project(yaw, pitch, roll))
            assertEquals(yaw.toFloat(), p.yaw, 0.01f, "yaw for $yaw/$pitch/$roll")
            assertEquals(pitch.toFloat(), p.pitch, 0.01f, "pitch for $yaw/$pitch/$roll")
            assertEquals(roll.toFloat(), p.roll, 0.01f, "roll for $yaw/$pitch/$roll")
        }
    }

    @Test
    fun robustToLandmarkNoise() {
        val p = Landmark3dPoseEstimator.poseFromLandmarks(project(50.0, -15.0, 20.0, scale = 100.0, noise = 1.5))
        assertEquals(50f, p.yaw, 3f)
        assertEquals(-15f, p.pitch, 3f)
        assertEquals(20f, p.roll, 3f)
    }

    @Test
    fun angleHelpers() {
        assertEquals(-170f, Landmark3dPoseEstimator.normaliseAngle(190f))
        assertEquals(180f, Landmark3dPoseEstimator.normaliseAngle(-180f))
        assertEquals(20f, Landmark3dPoseEstimator.angleDiff(170f, -170f), 1e-4f)
    }

    @Test
    fun solve4SolvesLinearSystem() {
        val a = arrayOf(doubleArrayOf(4.0, 1.0, 0.0, 2.0), doubleArrayOf(1.0, 3.0, 1.0, 0.0), doubleArrayOf(0.0, 1.0, 5.0, 1.0), doubleArrayOf(2.0, 0.0, 1.0, 6.0))
        val x = arrayOf(doubleArrayOf(1.0), doubleArrayOf(-2.0), doubleArrayOf(0.5), doubleArrayOf(3.0))
        val b = Array(4) { i -> doubleArrayOf((0 until 4).sumOf { a[i][it] * x[it][0] }) }
        val got = Landmark3dPoseEstimator.solve4(a, b)
        for (i in 0 until 4) assertEquals(x[i][0], got[i][0], 1e-9)
    }
}
