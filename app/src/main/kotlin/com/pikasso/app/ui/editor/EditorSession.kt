package com.pikasso.app.ui.editor

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import com.pikasso.app.data.PresetStore
import com.pikasso.app.engine.BitmapImage
import com.pikasso.app.engine.PhotoIO
import com.pikasso.app.graph
import com.pikasso.core.image.OverlayImage
import com.pikasso.core.pipeline.AnonymizeSettings
import com.pikasso.core.pipeline.Anonymizer
import com.pikasso.core.pipeline.CancelledException
import com.pikasso.core.pipeline.FaceOutcome
import com.pikasso.core.pipeline.FaceSelection
import com.pikasso.core.pipeline.IdentityMode
import com.pikasso.core.pipeline.PreparedPhoto
import com.pikasso.core.pipeline.Preset
import com.pikasso.core.pipeline.ProgressListener
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Base64
import kotlin.random.Random

data class EditorState(
    val presetId: String? = null,
    val name: String = "",
    val settings: AnonymizeSettings = AnonymizeSettings.pickedLook(),
    /** The identity locked in the preset being edited; cleared when an identity setting changes. */
    val locked: FloatArray? = null,
    val before: ImageBitmap? = null,
    val after: ImageBitmap? = null,
    val faces: List<FaceOutcome> = emptyList(),
    val busy: Boolean = false,
    val stage: String = "",
    val progress: Float = 0f,
    /** When the running preview started (elapsed-realtime clock), for the on-screen timer. */
    val startedAt: Long = 0,
    /** The settings changed since the preview was made: it no longer shows them. */
    val stale: Boolean = false,
    val error: String? = null,
    val renderMs: Long = 0,
    val saved: Boolean = false,
    val canSave: Boolean = false,
)

/**
 * The setup screen's work: the picked photo, its analysis, the running preview
 * and its result. It lives with the app, not the screen, so rotating the phone
 * or any other configuration change neither restarts nor loses a preview; and
 * nothing runs until Start is pressed. Settings changes only mark the preview
 * out of date.
 */
class EditorSession(private val app: Application) {
    private val g get() = app.graph
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val _state = MutableStateFlow(EditorState())
    val state: StateFlow<EditorState> = _state.asStateFlow()

    /** Which preset (null: a new one) the session is editing. */
    private var editing: String? = null
    private var opened = false
    private var source: Bitmap? = null
    private var prepared: PreparedPhoto? = null
    private var lastLocked: FloatArray? = null
    private var thumbnail: Bitmap? = null
    private var job: Job? = null
    /** The setup photo's main face, kept in a preset made with "Only my face". */
    private var owner: FloatArray? = null

    /** Starts editing [presetId]; reopening the one already open keeps the photo and the preview. */
    fun open(presetId: String?) {
        if (opened && presetId == editing && !_state.value.saved) return
        stop()
        opened = true
        editing = presetId
        source = null; prepared = null; lastLocked = null; thumbnail = null; owner = null
        val p = g.presets.get(presetId)
        _state.value = if (p != null) EditorState(presetId = p.id, name = p.name, settings = p.settings, locked = p.lockedEmbedding) else EditorState()
    }

    fun pickPhoto(uri: Uri) {
        stop()
        scope.launch {
            _state.update { it.copy(busy = true, stage = "Opening photo", error = null, after = null, faces = emptyList()) }
            g.log.write("setup: opening a photo")
            val bmp = runCatching { withContext(Dispatchers.IO) { PhotoIO.decode(app, uri, PREVIEW_PIXELS) } }
                .getOrElse { e ->
                    g.log.write("setup: could not open the photo: $e")
                    _state.update { it.copy(busy = false, stage = "", error = "Could not open the photo: ${e.message}") }
                    return@launch
                }
            source?.recycle()
            source = bmp
            prepared = null
            g.log.write("setup: photo ${bmp.width}x${bmp.height} ready; press Start")
            _state.update { it.copy(before = bmp.asImageBitmap(), after = null, busy = false, stage = "", stale = false, renderMs = 0) }
        }
    }

    /** Applies a settings change; identity-defining changes drop a locked identity. Nothing re-runs by itself. */
    fun change(next: (AnonymizeSettings) -> AnonymizeSettings) {
        val old = _state.value.settings
        val new = next(old)
        if (new == old) return
        val identityChanged = new.difference != old.difference || new.seed != old.seed ||
            new.keepAge != old.keepAge || new.identityMode != old.identityMode ||
            new.look != old.look || new.change != old.change
        _state.update {
            it.copy(
                settings = new, locked = if (identityChanged) null else it.locked,
                canSave = if (identityChanged) false else it.canSave, stale = it.after != null,
            )
        }
    }

    fun anotherFace() = change { it.copy(seed = Random.nextLong(1, 1_000_000), look = null) }

    /** Back to the look the owner picked, keeping the realism sliders. */
    fun pickedLook() = change { AnonymizeSettings.pickedLook().copy(realism = it.realism) }

    fun unlock() = _state.update { it.copy(locked = null, canSave = false, stale = it.after != null) }

    /** Runs the preview with the current settings. */
    fun start() {
        val bmp = source ?: return
        if (job?.isActive == true) return
        job = scope.launch { run(bmp) }
    }

    fun stop() {
        val j = job ?: return
        if (j.isActive) {
            g.log.write("setup: stopped by the user")
            j.cancel()
        }
        job = null
        _state.update { it.copy(busy = false, stage = "") }
    }

    private suspend fun run(bmp: Bitmap) {
        val s = _state.value
        val t0 = android.os.SystemClock.elapsedRealtime()
        _state.update { it.copy(busy = true, stage = "Waiting for the models", progress = 0f, error = null, startedAt = t0) }
        g.log.write("setup: start, settings ${s.settings}")
        g.log.write("setup: ${g.log.memory()}")
        val me = kotlin.coroutines.coroutineContext[Job]
        val cancelled = { me?.isActive == false }
        try {
            val (out, result, thumb) = g.engine.use { a ->
                withContext(Dispatchers.Default) {
                    val original = BitmapImage(bmp)
                    var lastStage = ""
                    val progress = ProgressListener { stage, f ->
                        _state.update { it.copy(stage = stage, progress = f) }
                        if (stage != lastStage) { lastStage = stage; g.log.write("progress %3.0f%% %s".format(f * 100, stage)) }
                    }
                    val photo = prepared ?: a.prepare(original, progress, cancelled).also { prepared = it }
                    val overlay = OverlayImage(original)
                    val locked = if (s.settings.identityMode == IdentityMode.SAME_FAKE) s.locked else null
                    // The setup photo's largest face is the owner: "Only my face" changes faces like it.
                    owner = photo.faces.maxByOrNull { it.box.area }?.embedding
                    val result = a.anonymize(photo, overlay, s.settings, locked, progress, cancelled, owner = owner)
                    val out = bmp.copy(Bitmap.Config.ARGB_8888, true)
                    overlay.applyTo(BitmapImage(out))
                    val primary = photo.faces.firstOrNull { it.index == result.primaryFace }
                    val thumb = primary?.let { PhotoIO.toBitmap(Anonymizer.faceThumbnail(BitmapImage(out), it)) }
                    Triple(out, result, thumb)
                }
            }
            if (!scope.isActive) return
            lastLocked = if (s.settings.identityMode == IdentityMode.SAME_FAKE) (s.locked ?: result.lockedTarget) else result.lockedTarget
            thumbnail = thumb
            val ms = android.os.SystemClock.elapsedRealtime() - t0
            g.log.write("setup: done in $ms ms; " + result.faces.joinToString { "face ${it.index}: ${it.renderer} similarity %.2f".format(it.similarity) })
            g.log.write("setup: ${g.log.memory()}")
            _state.update {
                it.copy(
                    after = out.asImageBitmap(), faces = result.faces, busy = false, stage = "",
                    renderMs = ms, canSave = true, stale = it.settings != s.settings,
                    error = if (result.faces.isEmpty()) "No faces found in this photo. Try another one." else null,
                )
            }
        } catch (e: CancelledException) {
            g.log.write("setup: cancelled")
            _state.update { it.copy(busy = false, stage = "") }
        } catch (e: kotlinx.coroutines.CancellationException) {
            g.log.write("setup: cancelled")
            throw e
        } catch (e: Throwable) {
            g.log.write("setup: FAILED: ${e.stackTraceToString().take(4000)}")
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
            lockedEmbedding = if (s.canSave && !s.stale) lastLocked else s.locked,
            thumbnailPng = thumbnail?.let { Base64.getEncoder().encodeToString(PhotoIO.png(it)) } ?: existing?.thumbnailPng,
            ownerEmbedding = if (s.settings.faces == FaceSelection.MINE) owner ?: existing?.ownerEmbedding else null,
        )
        g.presets.save(preset)
        g.settings.update { it.copy(onboarded = true, defaultPresetId = it.defaultPresetId ?: preset.id) }
        g.log.write("setup: saved preset")
        editing = preset.id
        _state.update { it.copy(presetId = preset.id, name = preset.name, saved = true) }
    }

    /** After the screen has reacted to a save. */
    fun consumeSaved() {
        _state.update { it.copy(saved = false) }
        opened = false
    }

    companion object {
        /** The setup preview works on up to 16 MP; batch jobs use the full photo. */
        const val PREVIEW_PIXELS = 16_000_000L
    }
}
