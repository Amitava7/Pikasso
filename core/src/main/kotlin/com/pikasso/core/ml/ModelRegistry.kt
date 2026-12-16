package com.pikasso.core.ml

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.DoubleBuffer
import java.nio.FloatBuffer

/** Creates ONNX Runtime sessions. The app's version picks NPU/GPU/NNAPI/CPU per model. */
fun interface SessionFactory {
    fun create(env: OrtEnvironment, spec: ModelSpec, file: File): OrtSession
}

/** Plain CPU sessions: what the desktop tests use, and the app's last fallback. */
class CpuSessionFactory(private val intraOpThreads: Int = 0) : SessionFactory {
    override fun create(env: OrtEnvironment, spec: ModelSpec, file: File): OrtSession {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (intraOpThreads > 0) opts.setIntraOpNumThreads(intraOpThreads)
        OrtTuning.forSize(opts, file)
        return env.createSession(file.absolutePath, opts)
    }
}

object OrtTuning {
    /** Models above this size (the diffusion UNet) trade a little speed for memory. */
    const val LARGE_MODEL_BYTES = 1_000_000_000L

    /**
     * ONNX Runtime's CPU arena grows in powers of two and keeps what it took,
     * and memory patterns pre-plan every activation buffer: on a 3.4 GB UNet
     * together they add gigabytes. Plain allocation keeps the peak close to
     * the weights plus one pass's activations.
     */
    fun forSize(opts: OrtSession.SessionOptions, file: File) {
        if (file.length() < LARGE_MODEL_BYTES) return
        opts.setCPUArenaAllocator(false)
        opts.setMemoryPatternOptimization(false)
    }
}

/** Finds the file for a model on disk, or returns null if it is not installed. */
fun interface ModelLocator {
    fun locate(spec: ModelSpec): File?
}

class DirectoryModelLocator(private val dir: File) : ModelLocator {
    override fun locate(spec: ModelSpec): File? = File(dir, spec.fileName).takeIf { it.isFile && it.length() > 0 }
}

/**
 * Hands out one lazily created session per model and closes them together.
 * Thread-safe; sessions themselves may be run from several threads.
 */
class ModelRegistry(
    private val locator: ModelLocator,
    private val factory: SessionFactory = CpuSessionFactory(),
) : AutoCloseable {

    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessions = HashMap<String, OrtSession>()

    fun has(spec: ModelSpec): Boolean = locator.locate(spec) != null

    fun file(spec: ModelSpec): File =
        locator.locate(spec) ?: throw MissingModelException(spec)

    @Synchronized
    fun session(spec: ModelSpec): OrtSession =
        sessions.getOrPut(spec.id) {
            val f = file(spec)
            com.pikasso.core.Diagnostics.log { "loading model ${spec.id} (${f.length() / 1_000_000} MB)" }
            com.pikasso.core.Diagnostics.timed("loaded model ${spec.id}") { factory.create(env, spec, f) }
        }

    @Synchronized
    fun release(spec: ModelSpec) {
        sessions.remove(spec.id)?.close()
    }

    @Synchronized
    override fun close() {
        sessions.values.forEach { runCatching { it.close() } }
        sessions.clear()
    }
}

class MissingModelException(val spec: ModelSpec) :
    IllegalStateException("Model '${spec.id}' (${spec.fileName}) is not installed")

/** Small helpers around the ONNX Runtime Java API. */
object Onnx {

    fun floatBuffer(data: FloatArray): FloatBuffer {
        val fb = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        fb.put(data).rewind()
        return fb
    }

    fun tensor(env: OrtEnvironment, data: FloatArray, vararg shape: Long): OnnxTensor =
        OnnxTensor.createTensor(env, floatBuffer(data), shape)

    /** A scalar input whose element type is read from the model (CodeFormer's weight is a double). */
    fun scalar(env: OrtEnvironment, session: OrtSession, name: String, value: Double, shape: LongArray = LongArray(0)): OnnxTensor {
        val info = session.inputInfo[name]?.info as? TensorInfo
            ?: throw IllegalArgumentException("model has no input '$name'")
        return when (info.type) {
            OnnxJavaType.DOUBLE -> OnnxTensor.createTensor(env, DoubleBuffer.wrap(doubleArrayOf(value)), shape)
            OnnxJavaType.FLOAT -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(value.toFloat())), shape)
            else -> throw IllegalArgumentException("unsupported scalar type ${info.type} for '$name'")
        }
    }

    /** Runs [session] and returns the requested outputs as float arrays. */
    fun run(session: OrtSession, inputs: Map<String, OnnxTensor>, outputs: Set<String>? = null): Map<String, FloatArray> {
        try {
            val result = if (outputs == null) session.run(inputs) else session.run(inputs, outputs)
            result.use { r ->
                val out = LinkedHashMap<String, FloatArray>()
                for (entry in r) {
                    val t = entry.value as OnnxTensor
                    val fb = t.floatBuffer
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    out[entry.key] = arr
                }
                return out
            }
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    /** Runs a single-input model and returns its outputs in declaration order. */
    fun runSingle(env: OrtEnvironment, session: OrtSession, input: FloatArray, shape: LongArray): List<FloatArray> {
        val name = session.inputNames.first()
        val outs = run(session, mapOf(name to tensor(env, input, *shape)))
        return session.outputNames.map { outs.getValue(it) }
    }

    fun inputShape(session: OrtSession, name: String = session.inputNames.first()): LongArray =
        (session.inputInfo.getValue(name).info as TensorInfo).shape
}
