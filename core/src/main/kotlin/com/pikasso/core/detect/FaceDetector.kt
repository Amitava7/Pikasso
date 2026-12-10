package com.pikasso.core.detect

import com.pikasso.core.face.DetectedFace
import com.pikasso.core.geometry.Box
import com.pikasso.core.geometry.nms
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.PixelImage

data class DetectOptions(
    /** Smallest face side, in image pixels, that must still be found. */
    val minFaceSize: Int = 40,
    val scoreThreshold: Float = 0.5f,
    /** Orientations (degrees) the whole picture is searched in, so any roll is caught. */
    val rotations: List<Int> = listOf(0, 90, 180, 270),
    /** Orientations used for the high-resolution tiles that find small faces. */
    val tileRotations: List<Int> = listOf(0),
    /** Only search inside this rectangle (used when re-detecting for verification). */
    val region: IntRect? = null,
    val maxFaces: Int = 128,
)

/** Finds faces. Implementations: SCRFD (ONNX), MediaPipe (Android), and combinations. */
interface FaceDetector {
    val name: String
    fun detect(image: PixelImage, options: DetectOptions = DetectOptions()): List<DetectedFace>
}

/**
 * Runs several detectors and merges what they find. The first detector is the
 * primary one; faces from the others are added only where the primary found
 * nothing, so a MediaPipe hit fills a gap SCRFD left rather than duplicating it.
 */
class CompositeDetector(private val detectors: List<FaceDetector>) : FaceDetector {
    override val name = detectors.joinToString("+") { it.name }

    override fun detect(image: PixelImage, options: DetectOptions): List<DetectedFace> {
        val merged = ArrayList<DetectedFace>()
        for (d in detectors) {
            val found = runCatching { d.detect(image, options) }.getOrElse { emptyList() }
            for (f in found) {
                val duplicate = merged.any { it.box.iou(f.box) > 0.3f || f.box.coveredBy(it.box) > 0.6f || it.box.coveredBy(f.box) > 0.6f }
                if (!duplicate) merged += f
            }
        }
        return merged.sortedByDescending { it.box.area }.take(options.maxFaces)
    }
}

/** Merges detections from several passes: NMS, then drops boxes mostly inside a stronger one. */
fun mergeDetections(all: List<DetectedFace>, iou: Float = 0.4f): List<DetectedFace> {
    if (all.isEmpty()) return all
    val keep = nms(all.map { it.box }, FloatArray(all.size) { all[it].score }, iou).map { all[it] }
    val out = ArrayList<DetectedFace>()
    for (f in keep) { // descending score
        val nested = out.any { o -> f.box.coveredBy(o.box) > 0.65f || o.box.coveredBy(f.box) > 0.65f }
        if (!nested) out += f
    }
    return out
}

internal fun Box.clampTo(w: Int, h: Int) =
    Box(x1.coerceIn(0f, w.toFloat()), y1.coerceIn(0f, h.toFloat()), x2.coerceIn(0f, w.toFloat()), y2.coerceIn(0f, h.toFloat()))
