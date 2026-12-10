package com.pikasso.app.engine

import android.content.Context
import android.util.Log
import com.pikasso.app.data.AppSettings
import com.pikasso.app.ml.AndroidSessionFactory
import com.pikasso.app.ml.MediaPipeDetector
import com.pikasso.app.models.ModelStore
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelRegistry
import com.pikasso.core.pipeline.Anonymizer
import com.pikasso.core.pipeline.PipelineFactory
import com.pikasso.core.render.InSwapperRenderer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Owns the loaded models. One photo is processed at a time (the setup screen
 * and batch jobs take turns), because the models alone use a few gigabytes.
 * Models load on first use and are released when the app goes idle in the
 * background.
 */
class Engine(
    private val context: Context,
    private val models: ModelStore,
    private val settings: AppSettings,
) {
    val sessions = AndroidSessionFactory(context) { settings.current.backend }

    private val mutex = Mutex()
    private var registry: ModelRegistry? = null
    private var mediapipe: MediaPipeDetector? = null
    private var anonymizer: Anonymizer? = null
    @Volatile private var stale = false

    private val _loading = MutableStateFlow(false)
    /** True while models are being loaded and checked. */
    val loading: StateFlow<Boolean> = _loading.asStateFlow()

    suspend fun <T> use(block: suspend (Anonymizer) -> T): T = mutex.withLock {
        val a = withContext(Dispatchers.Default) { ensure() }
        block(a)
    }

    /** Call after models or the backend setting change: the next use reloads. */
    fun invalidate() {
        stale = true
        releaseIfIdle()
    }

    /** Frees the models unless a photo is being processed right now. */
    fun releaseIfIdle() {
        if (mutex.tryLock()) {
            try {
                close()
            } finally {
                mutex.unlock()
            }
        }
    }

    private fun ensure(): Anonymizer {
        if (stale) {
            close(); stale = false
        }
        anonymizer?.let { return it }
        val missing = models.missingRequired()
        check(missing.isEmpty()) { "Models missing: ${missing.joinToString { it.fileName }}" }
        _loading.value = true
        try {
            disableOrtTelemetry()
            val reg = ModelRegistry(models.locator, sessions)
            val mp = if (models.isInstalled(ModelCatalog.FACE_LANDMARKER)) {
                runCatching { MediaPipeDetector(context, models.file(ModelCatalog.FACE_LANDMARKER)) }
                    .onFailure { Log.w(TAG, "MediaPipe unavailable", it) }.getOrNull()
            } else null
            val pipeline = PipelineFactory.build(reg, extraDetectors = listOfNotNull(mp), emapLoader = ::cachedEmap)
            registry = reg
            mediapipe = mp
            return Anonymizer(pipeline).also { anonymizer = it }
        } finally {
            _loading.value = false
        }
    }

    private fun close() {
        anonymizer = null
        mediapipe?.close(); mediapipe = null
        registry?.close(); registry = null
    }

    /**
     * InSwapper's 512x512 "emap" sits at the end of a 555 MB file; it is read
     * once and kept next to the model so later launches skip the parse.
     */
    private fun cachedEmap(model: File): FloatArray {
        val cache = File(model.path + ".emap")
        val n = 512 * 512
        if (cache.isFile && cache.length() == n * 4L && cache.lastModified() >= model.lastModified()) {
            val bb = ByteBuffer.wrap(cache.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            return FloatArray(n).also { bb.asFloatBuffer().get(it) }
        }
        val emap = InSwapperRenderer.loadEmap(model)
        runCatching {
            val bb = ByteBuffer.allocate(emap.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            bb.asFloatBuffer().put(emap)
            cache.writeBytes(bb.array())
        }
        return emap
    }

    companion object {
        private const val TAG = "PikassoEngine"

        /** Belt and braces next to the manifest change: ORT's own telemetry switch, off. */
        fun disableOrtTelemetry() {
            runCatching { ai.onnxruntime.OrtEnvironment.getEnvironment().setTelemetry(false) }
                .onFailure { Log.w(TAG, "could not switch ONNX Runtime telemetry off", it) }
        }
    }
}
