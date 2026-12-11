package com.pikasso.app.work

import com.pikasso.core.pipeline.Preset
import com.pikasso.core.pipeline.PresetCodec
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.util.UUID

@Serializable
enum class BatchState { DRAFT, QUEUED, RUNNING, DONE, CANCELLED, FAILED }

@Serializable
enum class ItemStatus { PENDING, RUNNING, DONE, FAILED }

@Serializable
data class FaceSummary(
    val similarity: Float,
    val blurred: Boolean,
    val skipped: Boolean,
    val renderer: String,
    val yaw: Float,
    val attempts: Int,
    /** What the new face kept from the original ("man", "beard", "glasses"); empty for blurred faces and older batches. */
    val kept: List<String> = emptyList(),
)

@Serializable
data class BatchItem(
    val n: Int,
    /** The original, copied into the batch folder; kept for the before/after view until the batch is cleared. */
    val input: String,
    val name: String? = null,
    val status: ItemStatus = ItemStatus.PENDING,
    /** content:// URI of the saved, anonymised photo. */
    val output: String? = null,
    /** Small preview of the result, in the batch folder. */
    val thumb: String? = null,
    val faces: List<FaceSummary> = emptyList(),
    val error: String? = null,
    val millis: Long = 0,
) {
    val worst: Float? get() = faces.filter { !it.skipped }.maxOfOrNull { it.similarity }
    val flagged: Boolean get() = faces.any { it.blurred }
}

@Serializable
data class Batch(
    val id: String,
    val created: Long,
    val state: BatchState = BatchState.DRAFT,
    /** The preset as it was when the job started, so later edits do not change a running job. */
    val presetJson: String? = null,
    val presetName: String? = null,
    val items: List<BatchItem> = emptyList(),
    val error: String? = null,
) {
    val done get() = items.count { it.status == ItemStatus.DONE || it.status == ItemStatus.FAILED }
    fun preset(): Preset? = presetJson?.let { PresetCodec.decode(it) }
}

/** Batches as JSON in app storage; each batch folder also holds its originals and previews. */
class BatchStore(private val root: File) {
    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }
    private val _batches = MutableStateFlow<List<Batch>>(emptyList())
    val batches: StateFlow<List<Batch>> = _batches.asStateFlow()

    init {
        root.mkdirs()
        reload()
    }

    fun dir(id: String) = File(root, id)

    @Synchronized
    private fun reload() {
        _batches.value = root.listFiles { f -> f.isDirectory }.orEmpty()
            .mapNotNull { d -> runCatching { json.decodeFromString(Batch.serializer(), File(d, FILE).readText()) }.getOrNull() }
            .sortedByDescending { it.created }
    }

    fun get(id: String): Batch? = _batches.value.firstOrNull { it.id == id }

    /** The batch photos are being collected into, created on demand. */
    @Synchronized
    fun draft(): Batch = _batches.value.firstOrNull { it.state == BatchState.DRAFT }
        ?: Batch(UUID.randomUUID().toString(), System.currentTimeMillis()).also { write(it) }

    @Synchronized
    fun update(id: String, change: (Batch) -> Batch): Batch? {
        val current = File(dir(id), FILE).takeIf { it.isFile }?.let {
            runCatching { json.decodeFromString(Batch.serializer(), it.readText()) }.getOrNull()
        } ?: return null
        return change(current).also { write(it) }
    }

    @Synchronized
    fun updateItem(id: String, n: Int, change: (BatchItem) -> BatchItem) {
        update(id) { b -> b.copy(items = b.items.map { if (it.n == n) change(it) else it }) }
    }

    @Synchronized
    private fun write(b: Batch) {
        val d = dir(b.id).apply { mkdirs() }
        val tmp = File(d, "$FILE.tmp")
        tmp.writeText(json.encodeToString(Batch.serializer(), b))
        tmp.renameTo(File(d, FILE))
        reload()
    }

    /** Deletes the batch's private files (originals, previews). Saved photos stay in the gallery. */
    @Synchronized
    fun delete(id: String) {
        dir(id).deleteRecursively()
        reload()
    }

    /** Originals are not kept longer than needed: finished batches go after three days. */
    fun deleteExpired(maxAgeMs: Long = 3L * 24 * 3600 * 1000) {
        val now = System.currentTimeMillis()
        _batches.value.filter { it.state != BatchState.DRAFT && it.state != BatchState.QUEUED && it.state != BatchState.RUNNING && now - it.created > maxAgeMs }
            .forEach { delete(it.id) }
    }

    private companion object {
        const val FILE = "batch.json"
    }
}
