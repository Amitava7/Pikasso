package com.pikasso.app.data

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** Which hardware runs the models. */
@Serializable
enum class BackendMode {
    /** Fastest of NPU (QNN build), NNAPI, XNNPACK, checked model by model against the CPU. */
    AUTO,

    /** Plain CPU for everything: slowest, always exact. */
    CPU,
}

@Serializable
enum class OutputFormat(val extension: String, val mime: String) {
    JPEG("jpg", "image/jpeg"),
    PNG("png", "image/png"),
    WEBP("webp", "image/webp"),
}

@Serializable
data class Prefs(
    val backend: BackendMode = BackendMode.AUTO,
    val format: OutputFormat = OutputFormat.JPEG,
    /** JPEG and lossy WebP quality, 50..100. 100 for WebP means lossless. */
    val quality: Int = 95,
    /** Photos above this many megapixels are scaled down first; 0 keeps full resolution. */
    val maxMegapixels: Int = 0,
    val defaultPresetId: String? = null,
    /** Start straight away when photos arrive from the share sheet and a default preset is set. */
    val autoProcessShared: Boolean = true,
    /** Per-model download URL overrides, by model id. */
    val urlOverrides: Map<String, String> = emptyMap(),
    /** Set once the first preset has been saved, so first launch opens the setup screen. */
    val onboarded: Boolean = false,
)

/** App preferences, stored as one JSON value in private SharedPreferences. */
class AppSettings(context: Context) {
    private val sp = context.getSharedPreferences("pikasso", Context.MODE_PRIVATE)
    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }
    private val _prefs = MutableStateFlow(load())
    val prefs: StateFlow<Prefs> = _prefs.asStateFlow()
    val current: Prefs get() = _prefs.value

    private fun load(): Prefs = sp.getString(KEY, null)?.let {
        runCatching { json.decodeFromString(Prefs.serializer(), it) }.getOrNull()
    } ?: Prefs()

    @Synchronized
    fun update(change: (Prefs) -> Prefs) {
        val next = change(_prefs.value)
        sp.edit().putString(KEY, json.encodeToString(Prefs.serializer(), next)).apply()
        _prefs.value = next
    }

    private companion object {
        const val KEY = "prefs"
    }
}
