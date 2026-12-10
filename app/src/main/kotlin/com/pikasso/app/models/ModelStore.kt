package com.pikasso.app.models

import android.content.Context
import com.pikasso.app.data.AppSettings
import com.pikasso.core.ml.IntegrityException
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelDownloader
import com.pikasso.core.ml.ModelLocator
import com.pikasso.core.ml.ModelSource
import com.pikasso.core.ml.ModelSpec
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File

/** Where the model files live on the phone and which of them are installed. */
class ModelStore(context: Context, private val settings: AppSettings) {
    val dir: File = File(context.filesDir, "models").apply { mkdirs() }

    /** Bumped whenever files are added or removed, so screens refresh. */
    private val _version = MutableStateFlow(0)
    val version: StateFlow<Int> = _version.asStateFlow()

    /** Only complete files carry the final name: downloads and imports write to .part and rename after checking. */
    val locator = ModelLocator { spec -> File(dir, spec.fileName).takeIf { it.isFile && it.length() > 0 } }

    fun isInstalled(spec: ModelSpec) = locator.locate(spec) != null

    fun file(spec: ModelSpec) = File(dir, spec.fileName)

    fun canDownload(spec: ModelSpec) = spec.source !is ModelSource.Exported || urlOverride(spec) != null

    fun urlOverride(spec: ModelSpec): String? = settings.current.urlOverrides[spec.id]?.takeIf { it.isNotBlank() }

    /** Required models that are still missing; the app cannot anonymise until this is empty. */
    fun missingRequired(): List<ModelSpec> = ModelCatalog.ALL.filter { it.required && !isInstalled(it) }

    /** Everything that has a download source: required models plus the optional restorers and MediaPipe. */
    fun downloadSet(): List<ModelSpec> = ModelCatalog.ALL.filter { canDownload(it) }

    /** Bytes still to fetch for [specs], counting a shared archive once and subtracting partial downloads. */
    fun bytesToFetch(specs: List<ModelSpec>): Long =
        ModelDownloader.plan(dir, specs.filter { !isInstalled(it) }) { urlOverride(it) }.sumOf { (it.size - it.partBytes()).coerceAtLeast(0) }

    fun totalSize(specs: List<ModelSpec>): Long {
        val archives = HashSet<String>()
        return specs.sumOf { s ->
            when (val src = s.source) {
                is ModelSource.ZipEntry -> if (urlOverride(s) == null && archives.add(src.archive.id)) src.archive.sizeBytes else if (urlOverride(s) != null) s.sizeBytes else 0L
                else -> s.sizeBytes
            }
        }
    }

    fun delete(spec: ModelSpec) {
        file(spec).delete()
        File(dir, spec.fileName + ".part").delete()
        File(dir, spec.fileName + ".emap").delete()
        changed()
    }

    fun changed() {
        _version.value++
    }
}
