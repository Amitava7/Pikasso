package com.pikasso.core.e2e

import com.pikasso.core.detect.DetectOptions
import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.image.Border
import com.pikasso.core.image.ImageOps
import com.pikasso.core.ml.CpuSessionFactory
import com.pikasso.core.ml.DirectoryModelLocator
import com.pikasso.core.ml.ModelRegistry
import com.pikasso.core.pipeline.PipelineFactory
import com.pikasso.core.render.InSwapperRenderer
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Dumps what each model stage produces for a few photos (detections, pose,
 * embeddings, gender and age, and one InSwapper crop) so tools/compare_reference.py
 * can check them against the reference InsightFace implementation.
 *
 *   args: <models dir> <out dir> <swap source image> <image>...
 */
object ComponentDump {
    @JvmStatic
    fun main(args: Array<String>) {
        val models = File(args[0])
        val out = File(args[1]).apply { mkdirs() }
        val registry = ModelRegistry(DirectoryModelLocator(models), CpuSessionFactory(Runtime.getRuntime().availableProcessors()))
        val m = PipelineFactory.build(registry)
        fun arr(v: FloatArray) = JsonArray(v.map { JsonPrimitive(it) })
        val swapSource = DesktopImages.read(File(args[2]))
        val sourceFace = m.detector.detect(swapSource).maxBy { it.box.area }
        val sourceEmbedding = m.embedder.embed(swapSource, sourceFace.keypoints)
        val images = ArrayList<JsonObject>()
        for (path in args.drop(3)) {
            val img = DesktopImages.read(File(path))
            val t0 = System.currentTimeMillis()
            val faces = m.detector.detect(img, DetectOptions())
            val tDet = System.currentTimeMillis() - t0
            val rows = faces.map { f ->
                val pose = m.pose.estimate(img, f)
                val emb = m.embedder.embed(img, f.keypoints)
                val attr = m.attributes?.estimate(img, f.box, pose.pose.roll)
                JsonObject(
                    mapOf(
                        "box" to arr(floatArrayOf(f.box.x1, f.box.y1, f.box.x2, f.box.y2)),
                        "kps" to arr(f.keypoints),
                        "score" to JsonPrimitive(f.score),
                        "pass" to JsonPrimitive(f.passRotation),
                        "yaw" to JsonPrimitive(pose.pose.yaw), "pitch" to JsonPrimitive(pose.pose.pitch), "roll" to JsonPrimitive(pose.pose.roll),
                        "lm68" to (pose.landmarks68?.let { arr(it) } ?: JsonArray(emptyList())),
                        "embedding" to arr(emb),
                        "male" to JsonPrimitive(attr?.maleProbability ?: -1f),
                        "age" to JsonPrimitive(attr?.age ?: -1f),
                    ),
                )
            }
            println("${File(path).name}: ${faces.size} faces, detection ${tDet} ms")
            images += JsonObject(mapOf("file" to JsonPrimitive(File(path).absolutePath), "faces" to JsonArray(rows)))
            // InSwapper crop and output for the largest face, with the swap source's identity.
            val main = faces.maxByOrNull { it.box.area } ?: continue
            val swapper = m.renderers.renderers.filterIsInstance<InSwapperRenderer>().first()
            val m128 = FaceTemplates.align(main.keypoints, FaceTemplates.arcface(128))
            val crop = ImageOps.warpFromPixels(img, m128, 128, 128, Border.CONSTANT)
            val swapped = swapper.swapAligned(crop, sourceEmbedding)
            val stem = File(path).nameWithoutExtension
            writeFloats(File(out, "$stem.crop.f32"), crop.data)
            writeFloats(File(out, "$stem.swap.f32"), swapped.data)
            writeFloats(File(out, "$stem.m128.f32"), m128.toFloatArray())
        }
        writeFloats(File(out, "source_embedding.f32"), sourceEmbedding)
        File(out, "dump.json").writeText(JsonObject(mapOf("images" to JsonArray(images))).toString())
        registry.close()
    }

    private fun writeFloats(file: File, data: FloatArray) {
        val bb = ByteBuffer.allocate(data.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        data.forEach { bb.putFloat(it) }
        DataOutputStream(file.outputStream()).use { it.write(bb.array()) }
    }
}
