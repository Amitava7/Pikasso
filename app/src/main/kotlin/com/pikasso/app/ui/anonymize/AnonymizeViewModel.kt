package com.pikasso.app.ui.anonymize

import android.app.Application
import android.content.Intent
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import androidx.work.WorkManager
import com.pikasso.app.engine.PhotoIO
import com.pikasso.app.graph
import com.pikasso.app.work.AnonymizeWorker
import com.pikasso.app.work.Batch
import com.pikasso.app.work.BatchItem
import com.pikasso.app.work.BatchState
import com.pikasso.core.pipeline.PresetCodec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class JobProgress(val index: Int, val total: Int, val stage: String, val fraction: Float)

class AnonymizeViewModel(app: Application) : AndroidViewModel(app) {
    private val g = app.graph
    val batches: StateFlow<List<Batch>> = g.batches.batches
    val presets = g.presets.presets
    val prefs = g.settings.prefs

    private val _selectedPreset = MutableStateFlow(g.settings.current.defaultPresetId ?: g.presets.presets.value.firstOrNull()?.id)
    val selectedPreset: StateFlow<String?> = _selectedPreset.asStateFlow()

    private val _copying = MutableStateFlow(false)
    val copying: StateFlow<Boolean> = _copying.asStateFlow()

    val progress: StateFlow<JobProgress?> = WorkManager.getInstance(app)
        .getWorkInfosForUniqueWorkFlow(AnonymizeWorker.UNIQUE)
        .map { infos ->
            infos.firstOrNull { it.state == WorkInfo.State.RUNNING }?.progress?.let { d ->
                val total = d.getInt(AnonymizeWorker.KEY_TOTAL, 0)
                if (total == 0) null else JobProgress(
                    d.getInt(AnonymizeWorker.KEY_INDEX, 0), total,
                    d.getString(AnonymizeWorker.KEY_STAGE) ?: "", d.getFloat(AnonymizeWorker.KEY_FRACTION, 0f),
                )
            }
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), null)

    fun selectPreset(id: String) {
        _selectedPreset.value = id
    }

    /** Copies photos into the draft batch. With [autoStart], starts it with the default preset when one is set. */
    fun addPhotos(uris: List<Uri>, autoStart: Boolean = false) {
        if (uris.isEmpty()) return
        viewModelScope.launch {
            _copying.value = true
            val draft = g.batches.draft()
            val dir = File(g.batches.dir(draft.id), "in")
            val added = withContext(Dispatchers.IO) {
                var next = (draft.items.maxOfOrNull { it.n } ?: -1) + 1
                uris.mapNotNull { uri ->
                    val n = next++
                    runCatching {
                        val file = PhotoIO.copyIn(getApplication(), uri, File(dir, "$n.img"))
                        BatchItem(n = n, input = file.path, name = PhotoIO.displayName(getApplication(), uri))
                    }.getOrNull()
                }
            }
            g.batches.update(draft.id) { it.copy(items = it.items + added) }
            g.log.write("batch: added ${added.size} of ${uris.size} photo(s)" + if (autoStart) " (shared to the app)" else "")
            _copying.value = false
            val default = g.settings.current.defaultPresetId?.takeIf { g.presets.get(it) != null }
            if (autoStart && default != null && g.settings.current.autoProcessShared) {
                _selectedPreset.value = default
                start()
            }
        }
    }

    fun remove(item: BatchItem) {
        val draft = batches.value.firstOrNull { it.state == BatchState.DRAFT } ?: return
        File(item.input).delete()
        g.batches.update(draft.id) { b -> b.copy(items = b.items.filter { it.n != item.n }) }
    }

    fun start() {
        val draft = batches.value.firstOrNull { it.state == BatchState.DRAFT } ?: g.batches.batches.value.firstOrNull { it.state == BatchState.DRAFT } ?: return
        val preset = g.presets.get(_selectedPreset.value) ?: return
        if (draft.items.isEmpty()) return
        g.batches.update(draft.id) { it.copy(state = BatchState.QUEUED, presetJson = PresetCodec.encode(preset), presetName = preset.name) }
        g.log.write("batch: queued ${draft.items.size} photo(s)")
        AnonymizeWorker.start(getApplication(), draft.id)
    }

    fun cancel(batch: Batch) = AnonymizeWorker.cancel(getApplication(), batch.id)

    fun resume(batch: Batch) {
        g.batches.update(batch.id) { it.copy(state = BatchState.QUEUED) }
        AnonymizeWorker.start(getApplication(), batch.id)
    }

    fun clear(batch: Batch) {
        AnonymizeWorker.cancel(getApplication(), batch.id)
        g.batches.delete(batch.id)
    }

    fun shareIntent(batch: Batch): Intent? {
        val uris = ArrayList(batch.items.mapNotNull { it.output?.let(Uri::parse) })
        if (uris.isEmpty()) return null
        val send = if (uris.size == 1) {
            Intent(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, uris[0])
        } else {
            Intent(Intent.ACTION_SEND_MULTIPLE).putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
        }
        send.setType("image/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        return Intent.createChooser(send, "Share anonymised photos")
    }
}
