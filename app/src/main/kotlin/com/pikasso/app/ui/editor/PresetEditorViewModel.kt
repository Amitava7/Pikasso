package com.pikasso.app.ui.editor

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.viewModelScope
import com.pikasso.app.data.PresetStore
import com.pikasso.app.engine.BitmapImage
import com.pikasso.app.engine.PhotoIO
import com.pikasso.app.graph
import com.pikasso.core.image.OverlayImage
import com.pikasso.core.pipeline.AnonymizeSettings
import com.pikasso.core.pipeline.Anonymizer
import com.pikasso.core.pipeline.CancelledException
import com.pikasso.core.pipeline.FaceOutcome
import com.pikasso.core.pipeline.IdentityMode
import com.pikasso.core.pipeline.PreparedPhoto
import com.pikasso.core.pipeline.Preset
import com.pikasso.core.pipeline.ProgressListener
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Base64
import kotlin.coroutines.coroutineContext
import kotlin.random.Random

data class EditorState(
    val presetId: String? = null,
    val name: String = "",
    val settings: AnonymizeSettings = AnonymizeSettings(),
    /** The identity locked in the preset being edited; cleared when an identity setting changes. */
    val locked: FloatArray? = null,
    val before: ImageBitmap? = null,
    val after: ImageBitmap? = null,
    val faces: List<FaceOutcome> = emptyList(),
    val busy: Boolean = false,
    val stage: String = "",
    val progress: Float = 0f,
    val error: String? = null,
    val renderMs: Long = 0,
    val saved: Boolean = false,
    val canSave: Boolean = false,
)

/**
 * The setup screen: try settings on one photo, see the result and the scores,
 * save it all as a preset. The photo is analysed once; every change re-renders
 * from the cached analysis after the slider is released.
 */
class PresetEditorViewModel(app: Application, handle: SavedStateHandle) : AndroidViewModel(app) {
    private val g = app.graph
    private val _state = MutableStateFlow(EditorState())
    val state: StateFlow<EditorState> = _state.asStateFlow()

    private var source: Bitmap? = null
    private var prepared: PreparedPhoto? = null
    private var lastLocked: FloatArray? = null
    private var thumbnail: Bitmap? = null
    private var renderJob: Job? = null

    init {
        val id: String? = handle["presetId"]
        g.presets.get(id)?.let { p ->
            _state.value = EditorState(presetId = p.id, name = p.name, settings = p.settings, locked = p.lockedEmbedding)
        }
    }

    fun pickPhoto(uri: Uri) {
        renderJob?.cancel()
        viewModelScope.launch {
            _state.update { it.copy(busy = true, stage = "Opening photo", error = null, after = null, faces = emptyList()) }
            val bmp = runCatching { withContext(Dispatchers.IO) { PhotoIO.decode(getApplication(), uri, PREVIEW_PIXELS) } }
                .getOrElse { e -> _state.update { it.copy(busy = false, error = "Could not open the photo: ${e.message}") }; return@launch }
            source?.recycle()
            source = bmp
            prepared = null
            _state.update { it.copy(before = bmp.asImageBitmap(), after = null, busy = false) }
            render(0)
        }
    }

    /** Applies a settings change; identity-defining changes drop a locked identity. */
    fun change(next: (AnonymizeSettings) -> AnonymizeSettings) {
        val old = _state.value.settings
        val new = next(old)
        if (new == old) return
        val identityChanged = new.difference != old.difference || new.seed != old.seed ||
            new.keepGenderAge != old.keepGenderAge || new.identityMode != old.identityMode
        _state.update { it.copy(settings = new, locked = if (identityChanged) null else it.locked, canSave = if (identityChanged) false else it.canSave) }
        render()
    }

    fun anotherFace() = change { it.copy(seed = Random.nextLong(1, 1_000_000)) }

    fun unlock() {
        _state.update { it.copy(locked = null, canSave = false) }
        render()
    }

    fun render(delayMs: Long = 150) {
        if (source == null) return
        renderJob?.cancel()
        renderJob = viewModelScope.launch {
            delay(delayMs)
            runRender()
        }
    }

    private suspend fun runRender() {
        val bmp = source ?: return
        val s = _state.value
        val job = coroutineContext.job
        _state.update { it.copy(busy = true, stage = "Loading models", progress = 0f, error = null) }
        val t0 = System.currentTimeMillis()
        try {
            val (out, result, thumb) = g.engine.use { a ->
                withContext(Dispatchers.Default) {
                    val original = BitmapImage(bmp)
                    val progress = ProgressListener { stage, f -> _state.update { it.copy(stage = stage, progress = f) } }
                    val photo = prepared ?: a.prepare(original, progress) { !job.isActive }.also { prepared = it }
                    val overlay = OverlayImage(original)
                    val locked = if (s.settings.identityMode == IdentityMode.SAME_FAKE) s.locked else null
                    val result = a.anonymize(photo, overlay, s.settings, locked, progress) { !job.isActive }
                    val out = bmp.copy(Bitmap.Config.ARGB_8888, true)
                    overlay.applyTo(BitmapImage(out))
                    val primary = photo.faces.firstOrNull { it.index == result.primaryFace }
                    val thumb = primary?.let { PhotoIO.toBitmap(Anonymizer.faceThumbnail(BitmapImage(out), it)) }
                    Triple(out, result, thumb)
                }
            }
            lastLocked = if (s.settings.identityMode == IdentityMode.SAME_FAKE) (s.locked ?: result.lockedTarget) else result.lockedTarget
            thumbnail = thumb
            _state.update {
                it.copy(
                    after = out.asImageBitmap(), faces = result.faces, busy = false, stage = "",
                    renderMs = System.currentTimeMillis() - t0, canSave = true,
                    error = if (result.faces.isEmpty()) "No faces found in this photo. Try another one." else null,
                )
            }
        } catch (e: CancelledException) {
            // A newer render replaced this one.
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Throwable) {
            _state.update { it.copy(busy = false, stage = "", error = e.message ?: e.javaClass.simpleName) }
        }
    }

    fun save(name: String) {
        val s = _state.value
        val existing = g.presets.get(s.presetId)
        val preset = Preset(
            id = s.presetId ?: PresetStore.newId(),
            name = name.trim().ifEmpty { "Preset" },
            createdAt = existing?.createdAt ?: System.currentTimeMillis(),
            settings = s.settings,
            // Only an identity that was actually rendered with these settings is stored.
            lockedEmbedding = if (s.canSave) lastLocked else s.locked,
            thumbnailPng = thumbnail?.let { Base64.getEncoder().encodeToString(PhotoIO.png(it)) } ?: existing?.thumbnailPng,
        )
        g.presets.save(preset)
        g.settings.update { it.copy(onboarded = true, defaultPresetId = it.defaultPresetId ?: preset.id) }
        _state.update { it.copy(presetId = preset.id, name = preset.name, saved = true) }
    }

    override fun onCleared() {
        renderJob?.cancel()
        source = null
        prepared = null
    }

    companion object {
        /** The setup preview works on up to 16 MP; batch jobs use the full photo. */
        const val PREVIEW_PIXELS = 16_000_000L
    }
}
