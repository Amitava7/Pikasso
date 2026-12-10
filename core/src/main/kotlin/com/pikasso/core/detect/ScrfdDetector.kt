package com.pikasso.core.detect

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.face.DetectedFace
import com.pikasso.core.geometry.Affine
import com.pikasso.core.geometry.Box
import com.pikasso.core.geometry.nms
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.PixelImage
import com.pikasso.core.ml.Onnx
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * SCRFD-10GF (InsightFace det_10g) run as a set of passes:
 *
 *  - the whole picture in each of four orientations, so a face at any roll is
 *    within 45 degrees of upright in one of them;
 *  - a pyramid of 640x640 tiles at higher resolution, so faces down to
 *    [DetectOptions.minFaceSize] pixels reach the ~20 px the stride-8 anchors need.
 *
 * Every pass is an affine warp of the original pixels, so mapping results back
 * is exact, and the passes share one fixed input size (640x640) which keeps the
 * model happy on accelerators that need static shapes.
 */
class ScrfdDetector(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : FaceDetector {

    override val name = "scrfd"

    private val inputName = session.inputNames.first()
    private val outputNames = session.outputNames.toList()

    override fun detect(image: PixelImage, options: DetectOptions): List<DetectedFace> {
        val region = (options.region ?: IntRect.ofImage(image)).intersect(IntRect.ofImage(image))
        if (region.isEmpty) return emptyList()
        val found = ArrayList<DetectedFace>()
        for (pass in planPasses(region, options)) {
            found += runPass(image, pass, options)
        }
        val out = ArrayList<DetectedFace>()
        for (cluster in cluster(found)) {
            val best = chooseOrientation(cluster)
            val fromUprightPass = cluster.any { it.passRotation == 0 }
            val needsRefine = abs(inPassRoll(best)) > REFINE_ROLL || !fromUprightPass
            if (!needsRefine) {
                out += best
                continue
            }
            val refined = refine(image, best, best.roll) ?: refine(image, best, -best.passRotation.toFloat())
            when {
                refined != null -> out += refined
                // Found only by a rotated pass and not confirmed by a second look: keep it only if
                // the detector was sure, so patterns seen upside down do not become faces.
                fromUprightPass || best.score >= UNCONFIRMED_MIN_SCORE -> out += best
            }
        }
        return mergeDetections(out).take(options.maxFaces)
    }

    /** Groups detections of the same face from different passes. */
    private fun cluster(all: List<DetectedFace>): List<List<DetectedFace>> {
        val sorted = all.sortedByDescending { it.score }
        val used = BooleanArray(sorted.size)
        val out = ArrayList<List<DetectedFace>>()
        for (i in sorted.indices) {
            if (used[i]) continue
            val group = arrayListOf(sorted[i])
            used[i] = true
            for (j in i + 1 until sorted.size) {
                if (used[j]) continue
                val a = sorted[i].box
                val b = sorted[j].box
                if (a.iou(b) > CLUSTER_IOU || a.coveredBy(b) > 0.65f || b.coveredBy(a) > 0.65f) {
                    group += sorted[j]
                    used[j] = true
                }
            }
            out += group
        }
        return out
    }

    /**
     * SCRFD finds faces turned well past upright, but its keypoints are only
     * right when the face is near upright in the pass that saw it; in a pass
     * that shows the face upside down they come out scrambled, sometimes with
     * a higher score. So pick the detection whose own keypoints say the face
     * was most upright in its pass, and break near-ties by score.
     */
    private fun chooseOrientation(cluster: List<DetectedFace>): DetectedFace {
        if (cluster.size == 1) return cluster[0]
        val minTilt = cluster.minOf { abs(inPassRoll(it)) }
        return cluster.filter { abs(inPassRoll(it)) <= minTilt + 10f }.maxBy { it.score }
    }

    /** The face's roll as the pass that found it saw it. */
    private fun inPassRoll(f: DetectedFace) = normaliseDegrees(f.roll + f.passRotation)

    /**
     * Looks again in a crop around [face] turned by [rollDeg] so the face is
     * upright and about [REFINE_FACE] px big: SCRFD's keypoints are accurate
     * there whatever the original roll. Returns null if no face is found where
     * expected, which also exposes detections that were never faces.
     */
    private fun refine(image: PixelImage, face: DetectedFace, rollDeg: Float): DetectedFace? {
        val size = max(face.box.width, face.box.height).coerceAtLeast(8f)
        val scale = (REFINE_FACE / size).coerceAtMost(REFINE_MAX_UPSCALE)
        val m = Affine.centreCrop(face.box.cx.toDouble(), face.box.cy.toDouble(), SIZE.toInt(), scale, -rollDeg.toDouble())
        val input = ImageOps.warpFromPixels(image, m, SIZE.toInt(), SIZE.toInt(), Border.CONSTANT)
        val half = (size * scale / 2).toFloat()
        val c = (SIZE / 2).toFloat()
        val expected = Box(c - half, c - half, c + half, c + half)
        val hit = forward(input, REFINE_THRESHOLD).filter { it.box.iou(expected) > 0.25f }.maxByOrNull { it.box.iou(expected) * it.score }
            ?: return null
        val back = m.inverse()
        val mapped = toImage(hit, back, scale)
        // Keep the pass the face was first found in for callers that search by orientation,
        // but the keypoints (and so the roll) now come from the upright look.
        return mapped.copy(score = max(face.score, hit.score), passRotation = face.passRotation)
    }

    /** Maps a detection from input pixels back to the image: keypoints exactly, the box as the face's own size around its centre. */
    private fun toImage(d: RawDetection, back: Affine, scale: Double): DetectedFace {
        val b = d.box
        val cx = back.mapX(b.cx.toDouble(), b.cy.toDouble()).toFloat()
        val cy = back.mapY(b.cx.toDouble(), b.cy.toDouble()).toFloat()
        val hw = (b.width / scale / 2).toFloat()
        val hh = (b.height / scale / 2).toFloat()
        return DetectedFace(Box(cx - hw, cy - hh, cx + hw, cy + hh), back.mapPoints(d.kps), d.score, name)
    }

    /** One warp of the source into the 640x640 input, plus which detections it is trusted for. */
    internal data class Pass(
        val toInput: Affine,
        val rotation: Int,
        val level: Int,
        /** Detections at least this large (input px) belong to a coarser level and are ignored. */
        val maxFaceInput: Float,
        /** Tile edges that lie inside the picture; faces touching them are cut off and ignored. */
        val innerEdges: BooleanArray, // left, top, right, bottom
    )

    internal fun planPasses(region: IntRect, options: DetectOptions): List<Pass> {
        val passes = ArrayList<Pass>()
        val rw = region.width.toDouble()
        val rh = region.height.toDouble()
        val cx = region.x + rw / 2
        val cy = region.y + rh / 2
        val needed = MIN_INPUT_FACE / options.minFaceSize // input px per image px for the smallest face
        for (rot in options.rotations) {
            val swap = rot % 180 != 0
            val w = if (swap) rh else rw
            val h = if (swap) rw else rh
            val s = min(SIZE / w, SIZE / h)
            val m = Affine.translate(SIZE / 2.0, SIZE / 2.0)
                .after(Affine.scale(s))
                .after(Affine.rotate(Math.toRadians(rot.toDouble())))
                .after(Affine.translate(-cx, -cy))
            passes += Pass(m, rot, 0, Float.MAX_VALUE, BooleanArray(4))
        }
        // Finer levels: double the scale until the smallest face is big enough.
        val s0 = min(SIZE / rw, SIZE / rh)
        var scale = s0
        var level = 0
        while (scale < needed * 0.98) {
            val prev = scale
            scale = min(needed, scale * 2)
            level++
            for (rot in options.tileRotations) {
                val swap = rot % 180 != 0
                val w = (if (swap) rh else rw) * scale
                val h = (if (swap) rw else rh) * scale
                // rotated + scaled picture with its top-left at the origin
                val base = Affine.translate(w / 2, h / 2)
                    .after(Affine.scale(scale))
                    .after(Affine.rotate(Math.toRadians(rot.toDouble())))
                    .after(Affine.translate(-cx, -cy))
                val xs = tileStarts(w)
                val ys = tileStarts(h)
                // Faces that measured >= LARGE px at the previous level were already handled there.
                val maxFace = (LARGE_AT_PREVIOUS * scale / prev).toFloat()
                for (ty in ys) for (tx in xs) {
                    val inner = booleanArrayOf(tx > 0.0, ty > 0.0, tx + SIZE < w - 1, ty + SIZE < h - 1)
                    passes += Pass(Affine.translate(-tx, -ty).after(base), rot, level, maxFace, inner)
                }
            }
        }
        return passes
    }

    private fun tileStarts(length: Double): List<Double> {
        if (length <= SIZE) return listOf(0.0)
        val n = ceil((length - OVERLAP) / (SIZE - OVERLAP)).toInt()
        val step = (length - SIZE) / (n - 1)
        return List(n) { it * step }
    }

    private fun runPass(image: PixelImage, pass: Pass, options: DetectOptions): List<DetectedFace> {
        val input = ImageOps.warpFromPixels(image, pass.toInput, SIZE.toInt(), SIZE.toInt(), Border.CONSTANT)
        val raw = forward(input, options.scoreThreshold)
        val back = pass.toInput.inverse()
        val out = ArrayList<DetectedFace>()
        for (d in raw) {
            val b = d.box
            val faceSize = max(b.width, b.height)
            if (pass.level > 0) {
                if (faceSize >= pass.maxFaceInput) continue
                val m = EDGE_MARGIN
                if ((pass.innerEdges[0] && b.x1 < m) || (pass.innerEdges[1] && b.y1 < m) ||
                    (pass.innerEdges[2] && b.x2 > SIZE - m) || (pass.innerEdges[3] && b.y2 > SIZE - m)
                ) continue
            }
            out += toImage(d, back, pass.toInput.scale).copy(passRotation = pass.rotation)
        }
        return out
    }

    internal class RawDetection(val box: Box, val kps: FloatArray, val score: Float)

    /** Runs the network on a 640x640 RGB (0..255) image; returns detections in input pixels. */
    internal fun forward(input: FloatImage, threshold: Float): List<RawDetection> {
        val p = input.plane
        val blob = FloatArray(3 * p)
        for (i in 0 until 3 * p) blob[i] = (input.data[i] - 127.5f) / 128f
        val outs = Onnx.run(
            session,
            mapOf(inputName to Onnx.tensor(env, blob, 1, 3, input.height.toLong(), input.width.toLong())),
        )
        val dets = ArrayList<RawDetection>()
        val fmc = STRIDES.size
        for ((idx, stride) in STRIDES.withIndex()) {
            val scores = outs.getValue(outputNames[idx])
            val bbox = outs.getValue(outputNames[idx + fmc])
            val kps = outs.getValue(outputNames[idx + 2 * fmc])
            val fw = input.width / stride
            for (i in scores.indices) {
                val score = scores[i]
                if (score < threshold) continue
                val cell = i / ANCHORS
                val acx = (cell % fw) * stride.toFloat()
                val acy = (cell / fw) * stride.toFloat()
                val box = Box(
                    acx - bbox[i * 4] * stride, acy - bbox[i * 4 + 1] * stride,
                    acx + bbox[i * 4 + 2] * stride, acy + bbox[i * 4 + 3] * stride,
                )
                val k = FloatArray(10) { j -> (if (j % 2 == 0) acx else acy) + kps[i * 10 + j] * stride }
                dets += RawDetection(box, k, score)
            }
        }
        val keep = nms(dets.map { it.box }, FloatArray(dets.size) { dets[it].score }, NMS_IOU)
        return keep.map { dets[it] }
    }

    companion object {
        const val SIZE = 640.0
        private val STRIDES = intArrayOf(8, 16, 32)
        private const val ANCHORS = 2
        private const val NMS_IOU = 0.4f
        /** Face size in input pixels the finest anchors still find reliably. */
        private const val MIN_INPUT_FACE = 20.0
        private const val LARGE_AT_PREVIOUS = 48.0
        private const val OVERLAP = 160.0
        private const val EDGE_MARGIN = 3f
        private const val CLUSTER_IOU = 0.4f
        /** Faces rolled further than this in their pass get a second, upright look. */
        private const val REFINE_ROLL = 25f
        /** Face size (input px) for the upright look, and the most it may be enlarged. */
        private const val REFINE_FACE = 224.0
        private const val REFINE_MAX_UPSCALE = 6.0
        private const val REFINE_THRESHOLD = 0.3f
        /** Score a face seen only in a rotated pass needs when the upright look does not confirm it. */
        private const val UNCONFIRMED_MIN_SCORE = 0.75f

        fun normaliseDegrees(deg: Float): Float {
            var a = deg % 360f
            if (a > 180f) a -= 360f
            if (a <= -180f) a += 360f
            return a
        }
    }
}
