package com.pikasso.app.ml

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.util.Log
import com.pikasso.app.BuildConfig
import com.pikasso.app.data.BackendMode
import com.pikasso.core.ml.ModelSpec
import com.pikasso.core.ml.OrtTuning
import com.pikasso.core.ml.SessionFactory
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.DoubleBuffer
import java.util.EnumSet
import kotlin.math.sqrt

/** Execution backends, fastest first. */
enum class Backend(val label: String) {
    /** Qualcomm QNN on the Hexagon NPU, float16 (QNN build only). */
    QNN_HTP("NPU (QNN)"),

    /** Android NNAPI with float16 allowed; the vendor driver picks NPU or GPU. */
    NNAPI_FP16("NNAPI fp16"),

    /** ONNX Runtime's WebGPU backend on the GPU (Adreno through Vulkan). */
    WEBGPU("GPU (WebGPU)"),

    /** Android NNAPI, float32. */
    NNAPI("NNAPI"),

    /** XNNPACK: optimised ARM CPU kernels. */
    XNNPACK("XNNPACK"),

    /** ONNX Runtime's default CPU kernels: the reference. */
    CPU("CPU"),
}

@Serializable
data class BackendDecision(
    val backend: String,
    val ok: Boolean,
    val error: String? = null,
    val relError: Double = 0.0,
    val cosine: Double = 1.0,
    val ms: Double = 0.0,
)

/**
 * Picks the backend for each model the first time it is loaded. Every
 * accelerated backend must reproduce the CPU's output on a test input (cosine
 * >= 0.995 and relative error <= 5 % on every output) and be faster than the
 * CPU; otherwise the next one is tried. Decisions are remembered per model
 * file and app version, and Settings can clear them.
 */
class AndroidSessionFactory(
    context: Context,
    private val mode: () -> BackendMode,
) : SessionFactory {

    private val cacheFile = File(context.filesDir, "backend-decisions.json")
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = true }
    private val decisions: MutableMap<String, BackendDecision> = load().toMutableMap()
    private val _chosen = MutableStateFlow<Map<String, String>>(emptyMap())

    /** Model id to the backend it runs on, for Settings. */
    val chosen: StateFlow<Map<String, String>> = _chosen.asStateFlow()

    private val cpuThreads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8) - 2

    override fun create(env: OrtEnvironment, spec: ModelSpec, file: File): OrtSession {
        val candidates = when (mode()) {
            BackendMode.CPU -> listOf(Backend.CPU)
            BackendMode.AUTO -> available(env) + Backend.CPU
        }
        log("${spec.id}: backends to consider ${candidates.joinToString { it.label }}")
        var reference: Reference? = null
        for (backend in candidates) {
            if (backend == Backend.CPU) break
            val key = key(spec, file, backend)
            val known = decisions[key]
            if (known != null && !known.ok) {
                log("${spec.id}: skipping ${backend.label} (${known.error ?: "not faster than CPU"})")
                continue
            }
            if (known == null && reference == null) {
                // Measured (and its session closed) before the candidate opens, so a
                // large model such as the 3.4 GB diffusion UNet is never loaded twice.
                // A model that cannot be checked is not trusted on any accelerator.
                val t0 = System.nanoTime()
                reference = runCatching { Reference.measure(env, spec, file, openCpu(env, file)) }
                    .onFailure { log("${spec.id}: CPU reference failed: $it") }.getOrNull() ?: break
                log("${spec.id}: CPU reference ${"%.0f".format(reference.ms)} ms per run (measured in ${ms(t0)} ms)")
            }
            // Written before trying: if the app is killed or hangs while this backend
            // compiles or runs, it stays marked and is skipped from then on.
            if (known == null) remember(key, BackendDecision(backend.name, false, error = "did not finish testing (crash or hang)"))
            log("${spec.id}: trying ${backend.label}" + if (known != null) " (chosen before)" else "")
            val t1 = System.nanoTime()
            val session = runCatching { open(env, file, backend) }.getOrElse { e ->
                log("${spec.id}: ${backend.label} failed to open after ${ms(t1)} ms: ${e.message?.take(200)}")
                remember(key, BackendDecision(backend.name, false, error = e.message?.take(200)))
                null
            } ?: continue
            log("${spec.id}: ${backend.label} opened in ${ms(t1)} ms")
            if (known != null) return session.also { chose(spec, backend) }
            val ref = reference!!
            val t2 = System.nanoTime()
            val verdict = runCatching { ref.compare(env, session) }.getOrElse { e ->
                BackendDecision(backend.name, false, error = e.message?.take(200))
            }
            remember(key, verdict.copy(backend = backend.name))
            log(
                "${spec.id}: ${backend.label} tested in ${ms(t2)} ms: ok=${verdict.ok} ${"%.0f".format(verdict.ms)} ms per run " +
                    "(CPU ${"%.0f".format(ref.ms)}), cosine ${"%.4f".format(verdict.cosine)}${verdict.error?.let { ", $it" } ?: ""}",
            )
            if (verdict.ok && verdict.ms < ref.ms * 0.9) return session.also { chose(spec, backend) }
            if (verdict.ok) remember(key, verdict.copy(backend = backend.name, ok = false, error = "slower than CPU"))
            session.close()
        }
        val t3 = System.nanoTime()
        return openCpu(env, file).also {
            chose(spec, Backend.CPU)
            log("${spec.id}: using CPU (opened in ${ms(t3)} ms)")
        }
    }

    private fun ms(since: Long) = (System.nanoTime() - since) / 1_000_000

    private fun log(message: String) {
        Log.i(TAG, message)
        com.pikasso.core.Diagnostics.log { message }
    }

    /** Forgets every decision; models are re-checked the next time they load. */
    fun reset() {
        synchronized(decisions) { decisions.clear() }
        cacheFile.delete()
        _chosen.value = emptyMap()
    }

    fun decisionsFor(spec: ModelSpec): List<BackendDecision> = synchronized(decisions) {
        decisions.filterKeys { it.startsWith(spec.id + "|") }.values.toList()
    }

    private fun available(env: OrtEnvironment): List<Backend> {
        val providers = runCatching { OrtEnvironment.getAvailableProviders() }.getOrDefault(EnumSet.noneOf(OrtProvider::class.java))
        return buildList {
            if (OrtProvider.QNN in providers) add(Backend.QNN_HTP)
            if (OrtProvider.NNAPI in providers) add(Backend.NNAPI_FP16)
            if (OrtProvider.WEBGPU in providers) add(Backend.WEBGPU)
            if (OrtProvider.NNAPI in providers) add(Backend.NNAPI)
            if (OrtProvider.XNNPACK in providers) add(Backend.XNNPACK)
        }
    }

    private fun open(env: OrtEnvironment, file: File, backend: Backend): OrtSession {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        OrtTuning.forSize(opts, file)
        when (backend) {
            Backend.QNN_HTP -> {
                opts.addQnn(
                    mapOf(
                        "backend_path" to "libQnnHtp.so",
                        "htp_performance_mode" to "burst",
                        "htp_graph_finalization_optimization_mode" to "3",
                        "enable_htp_fp16_precision" to "1",
                    ),
                )
                // All or nothing: a model the NPU only partly takes would otherwise run mostly
                // on the CPU fallback (slower than plain CPU) without saying so.
                opts.addConfigEntry("session.disable_cpu_ep_fallback", "1")
            }
            Backend.NNAPI_FP16 -> opts.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED))
            Backend.WEBGPU -> opts.addWebGPU(emptyMap())
            Backend.NNAPI -> opts.addNnapi(EnumSet.of(NNAPIFlags.CPU_DISABLED))
            Backend.XNNPACK -> {
                opts.setIntraOpNumThreads(1)
                opts.addConfigEntry("session.intra_op.allow_spinning", "0")
                opts.addXnnpack(mapOf("intra_op_num_threads" to cpuThreads.toString()))
            }
            Backend.CPU -> return openCpu(env, file)
        }
        return env.createSession(file.absolutePath, opts)
    }

    private fun openCpu(env: OrtEnvironment, file: File): OrtSession {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(cpuThreads)
        OrtTuning.forSize(opts, file)
        return env.createSession(file.absolutePath, opts)
    }

    private fun chose(spec: ModelSpec, backend: Backend) {
        _chosen.value = _chosen.value + (spec.id to backend.label)
    }

    private fun key(spec: ModelSpec, file: File, backend: Backend) =
        "${spec.id}|${file.length()}|${file.lastModified()}|${backend.name}|${BuildConfig.VERSION_NAME}|$RULES"

    private fun remember(key: String, d: BackendDecision) {
        synchronized(decisions) {
            decisions[key] = d
            runCatching { cacheFile.writeText(json.encodeToString(DecisionFile.serializer(), DecisionFile(decisions.toMap()))) }
        }
    }

    private fun load(): Map<String, BackendDecision> = runCatching {
        json.decodeFromString(DecisionFile.serializer(), cacheFile.readText()).decisions
    }.getOrDefault(emptyMap())

    @Serializable
    private data class DecisionFile(val decisions: Map<String, BackendDecision>)

    /** CPU outputs and timing for one deterministic input. */
    private class Reference(
        val spec: ModelSpec,
        val inputs: Map<String, InputData>,
        val outputs: Map<String, FloatArray>,
        val ms: Double,
    ) {
        fun compare(env: OrtEnvironment, session: OrtSession): BackendDecision {
            val first = run(env, session, inputs) // warm-up, also compiles the graph
            val ms = time { run(env, session, inputs) }
            var worstRel = 0.0
            var worstCos = 1.0
            for ((name, want) in outputs) {
                val got = first[name] ?: return BackendDecision("", false, error = "missing output $name")
                if (got.size != want.size) return BackendDecision("", false, error = "output $name has ${got.size} values, expected ${want.size}")
                if (got.any { !it.isFinite() }) return BackendDecision("", false, error = "output $name has NaN/Inf")
                var dot = 0.0; var na = 0.0; var nb = 0.0; var diff = 0.0
                for (i in want.indices) {
                    val a = got[i].toDouble(); val b = want[i].toDouble()
                    dot += a * b; na += a * a; nb += b * b; diff += (a - b) * (a - b)
                }
                val rel = sqrt(diff) / (sqrt(nb) + 1e-6)
                val cos = if (na == 0.0 && nb == 0.0) 1.0 else dot / (sqrt(na * nb) + 1e-12)
                worstRel = maxOf(worstRel, rel)
                worstCos = minOf(worstCos, cos)
            }
            val ok = worstCos >= 0.995 && worstRel <= 0.05
            return BackendDecision("", ok, if (ok) null else "differs from CPU", worstRel, worstCos, ms)
        }

        companion object {
            fun measure(env: OrtEnvironment, spec: ModelSpec, file: File, cpu: OrtSession): Reference = cpu.use { s ->
                val inputs = TestInputs.forSession(spec, s)
                val outputs = run(env, s, inputs)
                val ms = time { run(env, s, inputs) }
                Reference(spec, inputs, outputs, ms)
            }

            private fun time(block: () -> Unit): Double {
                val t0 = System.nanoTime()
                block()
                return (System.nanoTime() - t0) / 1e6
            }

            fun run(env: OrtEnvironment, session: OrtSession, inputs: Map<String, InputData>): Map<String, FloatArray> {
                val tensors = inputs.mapValues { (_, d) -> d.tensor(env) }
                try {
                    session.run(tensors).use { result ->
                        val out = LinkedHashMap<String, FloatArray>()
                        for (e in result) {
                            val t = e.value as? OnnxTensor ?: continue
                            if ((t.info as TensorInfo).type != OnnxJavaType.FLOAT) continue
                            val fb = t.floatBuffer
                            out[e.key] = FloatArray(fb.remaining()).also { fb.get(it) }
                        }
                        return out
                    }
                } finally {
                    tensors.values.forEach { it.close() }
                }
            }
        }
    }

    companion object {
        private const val TAG = "PikassoBackend"

        /** Bumped when the way backends are tried changes, so earlier verdicts are re-checked. */
        private const val RULES = 2
    }
}

/** A test input: float data or a double scalar (CodeFormer's fidelity weight). */
class InputData(val shape: LongArray, val floats: FloatArray?, val double: Double?) {
    fun tensor(env: OrtEnvironment): OnnxTensor = if (floats != null) {
        val bb = ByteBuffer.allocateDirect(floats.size * 4).order(ByteOrder.nativeOrder())
        bb.asFloatBuffer().put(floats)
        OnnxTensor.createTensor(env, bb.asFloatBuffer(), shape)
    } else {
        OnnxTensor.createTensor(env, DoubleBuffer.wrap(doubleArrayOf(double ?: 0.5)), shape)
    }
}

/** Deterministic, image-like inputs shaped for each model. */
object TestInputs {
    /** Spatial size for models whose input size is dynamic. */
    private val sizes = mapOf("scrfd_10g" to 640L)

    fun forSession(spec: ModelSpec, session: OrtSession): Map<String, InputData> =
        session.inputInfo.mapValues { (name, node) ->
            val info = node.info as TensorInfo
            val shape = info.shape.mapIndexed { i, d ->
                when {
                    d > 0 -> d
                    i == 0 -> 1L
                    else -> sizes[spec.id] ?: 512L
                }
            }.toLongArray()
            when (info.type) {
                OnnxJavaType.DOUBLE -> InputData(shape, null, 0.7)
                else -> InputData(shape, pattern(shape, name), null)
            }
        }

    /** Smooth gradients plus a little texture, in -1..1; embedding-like inputs get unit length. */
    private fun pattern(shape: LongArray, name: String): FloatArray {
        val n = shape.fold(1L) { a, b -> a * b }.toInt()
        val out = FloatArray(n)
        var state = name.hashCode().toLong() xor 0x5DEECE66DL
        for (i in 0 until n) {
            state = state * 6364136223846793005L + 1442695040888963407L
            val noise = ((state ushr 33) and 0xFFFF).toFloat() / 65535f - 0.5f
            out[i] = (0.6f * kotlin.math.sin(i * 0.0137f) + 0.3f * kotlin.math.cos(i * 0.0031f) + 0.2f * noise).coerceIn(-1f, 1f)
        }
        if (shape.size == 2) { // embeddings such as InSwapper's source
            val norm = sqrt(out.sumOf { (it * it).toDouble() }).toFloat()
            for (i in out.indices) out[i] /= norm
        }
        return out
    }
}
