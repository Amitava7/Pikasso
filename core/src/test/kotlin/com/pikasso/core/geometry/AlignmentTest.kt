package com.pikasso.core.geometry

import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Alignment math. Expected numbers come from InsightFace 0.7.3
 * (`face_align.transform`, `face_align.estimate_norm`, which use skimage's
 * SimilarityTransform) so the crops fed to the models match the reference.
 */
class AlignmentTest {

    private val kps = floatArrayOf(210.3f, 180.7f, 265.9f, 176.2f, 240.1f, 215.5f, 218.4f, 248.8f, 262.0f, 245.1f)

    private fun assertAffine(expected: DoubleArray, actual: Affine, tol: Double = 1e-5) {
        val got = doubleArrayOf(actual.a, actual.b, actual.c, actual.d, actual.e, actual.f)
        for (i in expected.indices) assertEquals(expected[i], got[i], tol * maxOf(1.0, kotlin.math.abs(expected[i])), "element $i of $actual")
    }

    @Test
    fun centreCropMatchesInsightFaceTransform() {
        // face_align.transform(img, (100, 80), 192, 0.5, 30)
        val m = Affine.centreCrop(100.0, 80.0, 192, 0.5, 30.0)
        assertAffine(doubleArrayOf(0.4330127019, -0.25, 72.6987298108, 0.25, 0.4330127019, 36.3589838486), m, 1e-9)
    }

    @Test
    fun arcfaceAlignmentMatchesEstimateNorm() {
        assertAffine(
            doubleArrayOf(0.61017076, -0.02689701, -84.27606111, 0.02689701, 0.61017076, -64.66177312),
            FaceTemplates.align(kps, FaceTemplates.arcface(112)),
        )
        // inswapper_128: same scale, template shifted 8 px right.
        assertAffine(
            doubleArrayOf(0.61017076, -0.02689701, -76.27606111, 0.02689701, 0.61017076, -64.66177312),
            FaceTemplates.align(kps, FaceTemplates.arcface(128)),
        )
        assertAffine(
            doubleArrayOf(2.44068306, -0.10758802, -305.10424442, 0.10758802, 2.44068306, -258.64709248),
            FaceTemplates.align(kps, FaceTemplates.arcface(512)),
        )
    }

    @Test
    fun similarityRecoversExactTransform() {
        val truth = Affine.translate(37.5, -12.25).after(Affine.rotate(0.7)).after(Affine.scale(1.8))
        val src = floatArrayOf(10f, 20f, 50f, 22f, 30f, 45f, 15f, 70f, 48f, 68f)
        val dst = truth.mapPoints(src)
        val est = Similarity.estimate(src, dst)
        assertAffine(doubleArrayOf(truth.a, truth.b, truth.c, truth.d, truth.e, truth.f), est, 1e-5)
        assertTrue(Similarity.residual(est, src, dst) < 1e-4)
        assertEquals(1.8, est.scale, 1e-6)
        assertEquals(0.7, est.rotation, 1e-6)
    }

    @Test
    fun similarityHandlesUpsideDownFaces() {
        // A face rolled 180 degrees: the estimate must be a rotation, never a reflection.
        val upside = Affine.rotateAbout(PI, 240.0, 210.0).mapPoints(kps)
        val m = FaceTemplates.align(upside, FaceTemplates.arcface(112))
        assertTrue(m.determinant > 0)
        val mapped = m.mapPoints(upside)
        val template = FaceTemplates.arcface(112)
        for (i in 0 until 5) {
            assertEquals(template[2 * i], mapped[2 * i], 3f)
            assertEquals(template[2 * i + 1], mapped[2 * i + 1], 3f)
        }
    }

    @Test
    fun inverseAndComposition() {
        val m = Affine.centreCrop(321.0, 123.0, 512, 1.7, -63.0)
        val p = Point(17.0, 42.0)
        val back = m.inverse().map(m.map(p))
        assertEquals(p.x, back.x, 1e-9)
        assertEquals(p.y, back.y, 1e-9)
        val t = Affine.translate(5.0, 7.0)
        val r = Affine.rotate(0.3)
        val q = r.after(t).map(p)
        val q2 = r.map(t.map(p))
        assertEquals(q2.x, q.x, 1e-12)
        assertEquals(q2.y, q.y, 1e-12)
        assertEquals(t.then(r), r.after(t))
    }

    @Test
    fun ffhqTemplateScales() {
        val t = FaceTemplates.ffhq(512)
        assertEquals(0.37691676f * 512, t[0], 1e-4f)
        assertEquals(0.72490465f * 512, t[9], 1e-4f)
    }

    @Test
    fun boxIouAndNms() {
        val a = Box(0f, 0f, 10f, 10f)
        val b = Box(5f, 0f, 15f, 10f)
        assertEquals(50f / 150f, a.iou(b), 1e-6f)
        val keep = nms(listOf(a, b, Box(100f, 100f, 110f, 110f), Box(1f, 1f, 10f, 10f)), floatArrayOf(0.9f, 0.8f, 0.7f, 0.95f), 0.4f)
        assertEquals(listOf(3, 1, 2), keep)
    }
}
