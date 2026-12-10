package com.pikasso.app.data

import com.pikasso.core.pipeline.Preset
import com.pikasso.core.pipeline.PresetCodec
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.util.UUID

/**
 * Presets as one JSON file each in app storage (never backed up). Import and
 * export use the same JSON through [PresetCodec], one preset or a bundle.
 */
class PresetStore(private val dir: File) {
    private val _presets = MutableStateFlow<List<Preset>>(emptyList())
    val presets: StateFlow<List<Preset>> = _presets.asStateFlow()

    init {
        dir.mkdirs()
        reload()
    }

    @Synchronized
    fun reload() {
        _presets.value = dir.listFiles { f -> f.isFile && f.name.endsWith(".json") }.orEmpty()
            .mapNotNull { f -> runCatching { PresetCodec.decode(f.readText()) }.getOrNull() }
            .sortedBy { it.createdAt }
    }

    fun get(id: String?): Preset? = id?.let { i -> _presets.value.firstOrNull { it.id == i } }

    @Synchronized
    fun save(preset: Preset) {
        val tmp = File(dir, "${preset.id}.json.tmp")
        tmp.writeText(PresetCodec.encode(preset))
        if (!tmp.renameTo(File(dir, "${preset.id}.json"))) {
            File(dir, "${preset.id}.json").writeText(PresetCodec.encode(preset)); tmp.delete()
        }
        reload()
    }

    fun rename(id: String, name: String) {
        val p = get(id) ?: return
        save(p.copy(name = name.trim().ifEmpty { p.name }))
    }

    @Synchronized
    fun delete(id: String) {
        File(dir, "$id.json").delete()
        reload()
    }

    /** Imports one preset or a bundle. Presets whose id already exists get a new id. Returns how many were added. */
    fun import(text: String): Int {
        val incoming = PresetCodec.decodeAll(text)
        val existing = _presets.value.map { it.id }.toMutableSet()
        for (p in incoming) {
            val id = if (p.id in existing) newId() else p.id
            existing += id
            save(p.copy(id = id))
        }
        return incoming.size
    }

    fun exportAll(): String = PresetCodec.encodeAll(_presets.value)

    fun export(id: String): String? = get(id)?.let { PresetCodec.encode(it) }

    companion object {
        fun newId(): String = UUID.randomUUID().toString()
    }
}
