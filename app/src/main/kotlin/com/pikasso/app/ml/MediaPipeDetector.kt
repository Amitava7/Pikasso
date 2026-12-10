package com.pikasso.app.ml

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.pikasso.app.engine.BitmapImage
import com.pikasso.core.detect.DetectOptions
import com.pikasso.core.detect.FaceDetector
import com.pikasso.core.face.DetectedFace
import com.pikasso.core.geometry.Box
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.PixelImage
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * MediaPipe Face Landmarker as a second detector: it adds faces SCRFD missed
 * and carries 478 3D landmarks per face. Head pose for every face comes from
 * the pipeline's own 68-point 3D model, so both detectors' faces are measured
 * the same way.
 *
 * MediaPipe's telemetry is disabled at build level (see app/build.gradle).
 */
class MediaPipeDetector(context: Context, modelFile: File, private val maxSide: Int = 1920) : FaceDetector, AutoCloseable {
    override val name = "mediapipe"

    private val landmarker: FaceLandmarker

    init {
        val bytes = modelFile.readBytes()
        val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
        buffer.rewind()
        val base = BaseOptions.builder().setModelAssetBuffer(buffer).setDelegate(Delegate.CPU).build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.IMAGE)
            .setNumFaces(MAX_FACES)
            .setMinFaceDetectionConfidence(0.5f)
            .setMinFacePresenceConfidence(0.5f)
            .setOutputFaceBlendshapes(false)
            .setOutputFacialTransformationMatrixes(false)
            .build()
        landmarker = FaceLandmarker.createFromOptions(context, options)
    }

    @Synchronized
    override fun detect(image: PixelImage, options: DetectOptions): List<DetectedFace> {
        val region = (options.region ?: IntRect(0, 0, image.width, image.height)).intersect(IntRect(0, 0, image.width, image.height))
        if (region.isEmpty) return emptyList()
        val scale = min(1.0, maxSide.toDouble() / max(region.width, region.height))
        val bitmap = scaledCopy(image, region, scale)
        val result = try {
            landmarker.detect(BitmapImageBuilder(bitmap).build())
        } finally {
            bitmap.recycle()
        }
        val faces = ArrayList<DetectedFace>()
        for (marks in result.faceLandmarks()) {
            if (marks.size < 468) continue
            val pts = FloatArray(marks.size * 3)
            var x1 = Float.MAX_VALUE; var y1 = Float.MAX_VALUE; var x2 = -Float.MAX_VALUE; var y2 = -Float.MAX_VALUE
            for ((i, m) in marks.withIndex()) {
                val x = region.x + m.x() * region.width
                val y = region.y + m.y() * region.height
                pts[3 * i] = x; pts[3 * i + 1] = y; pts[3 * i + 2] = m.z() * region.width
                x1 = min(x1, x); y1 = min(y1, y); x2 = max(x2, x); y2 = max(y2, y)
            }
            val box = Box(x1, y1, x2, y2)
            if (max(box.width, box.height) < options.minFaceSize) continue
            fun mid(a: Int, b: Int, axis: Int) = (pts[3 * a + axis] + pts[3 * b + axis]) / 2f
            val kps = floatArrayOf(
                mid(33, 133, 0), mid(33, 133, 1), // subject's right eye: the image's left in a frontal view
                mid(362, 263, 0), mid(362, 263, 1),
                pts[3 * 1], pts[3 * 1 + 1], // nose tip
                pts[3 * 61], pts[3 * 61 + 1], // mouth corners
                pts[3 * 291], pts[3 * 291 + 1],
            )
            faces += DetectedFace(box, kps, SCORE, name, landmarks3d = pts)
        }
        return faces
    }

    private fun scaledCopy(image: PixelImage, r: IntRect, scale: Double): Bitmap {
        if (image is BitmapImage && r.x == 0 && r.y == 0 && r.width == image.width && r.height == image.height) {
            val w = max(1, (r.width * scale).roundToInt())
            val h = max(1, (r.height * scale).roundToInt())
            return Bitmap.createScaledBitmap(image.bitmap, w, h, true).let {
                if (it === image.bitmap) it.copy(Bitmap.Config.ARGB_8888, false) else it
            }
        }
        // Generic path: point-sample rows of the region.
        val w = max(1, (r.width * scale).roundToInt())
        val h = max(1, (r.height * scale).roundToInt())
        val out = IntArray(w * h)
        val row = IntArray(r.width)
        for (y in 0 until h) {
            val sy = r.y + min(r.height - 1, ((y + 0.5) / scale).toInt())
            image.getPixels(row, 0, r.width, r.x, sy, r.width, 1)
            for (x in 0 until w) out[y * w + x] = row[min(r.width - 1, ((x + 0.5) / scale).toInt())]
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    override fun close() = landmarker.close()

    private companion object {
        const val MAX_FACES = 20
        /** MediaPipe reports no per-face score; its faces passed its own 0.5 detection threshold. */
        const val SCORE = 0.6f
    }
}
