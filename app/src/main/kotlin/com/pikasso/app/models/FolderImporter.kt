package com.pikasso.app.models

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import com.pikasso.core.ml.IntegrityException
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelDownloader
import com.pikasso.core.ml.ModelSource
import com.pikasso.core.ml.ModelSpec
import java.io.File
import java.io.IOException

/**
 * Installs models from a folder the user picks (for example copied over USB),
 * so the app can be set up without any network at all. Files are matched by
 * the catalog's file names; the InsightFace models can also come as the
 * original buffalo_l.zip. Every file is checked against the catalog hash.
 */
class FolderImporter(private val context: Context, private val store: ModelStore) {

    data class Report(val imported: List<String>, val failed: List<String>) {
        val summary: String
            get() = buildString {
                append(if (imported.isEmpty()) "No models found" else "Installed ${imported.size}: ${imported.joinToString()}")
                if (failed.isNotEmpty()) append("\nProblems: ${failed.joinToString()}")
            }
    }

    fun importFolder(tree: Uri, onStep: (String) -> Unit = {}): Report {
        val root = DocumentFile.fromTreeUri(context, tree) ?: return Report(emptyList(), listOf("Folder not readable"))
        val files = HashMap<String, DocumentFile>()
        fun scan(dir: DocumentFile, depth: Int) {
            for (f in dir.listFiles()) {
                val name = f.name ?: continue
                if (f.isDirectory && depth < 2) scan(f, depth + 1) else if (f.isFile) files.putIfAbsent(name, f)
            }
        }
        scan(root, 0)

        val imported = ArrayList<String>()
        val failed = ArrayList<String>()
        val missing = ModelCatalog.ALL.filter { !store.isInstalled(it) }
        for (spec in missing) {
            val doc = files[spec.fileName] ?: continue
            onStep("Copying ${spec.fileName}")
            runCatching { install(spec, doc.uri) }
                .onSuccess { imported += spec.fileName }
                .onFailure { failed += "${spec.fileName} (${it.message})" }
        }
        // InsightFace models still missing: look for the original archive.
        val fromZip = missing.filter { it.source is ModelSource.ZipEntry && !store.isInstalled(it) }
        for ((archive, specs) in fromZip.groupBy { (it.source as ModelSource.ZipEntry).archive }) {
            val doc = files["${archive.id}.zip"] ?: continue
            onStep("Unpacking ${archive.id}.zip")
            val tmp = File(store.dir, "${archive.id}.zip.part")
            runCatching {
                copy(doc.uri, tmp)
                ModelDownloader.verify(tmp, archive.sizeBytes, archive.sha256, "${archive.id}.zip")
                ModelDownloader(store.dir).unpack(tmp, specs.map { it to (it.source as ModelSource.ZipEntry).entry })
            }.onSuccess { imported += specs.map { it.fileName } }
                .onFailure { failed += "${archive.id}.zip (${it.message})" }
            tmp.delete()
        }
        store.changed()
        return Report(imported, failed)
    }

    /**
     * Copies every installed model into a folder the user picks (on the
     * phone's shared storage or an SD card), so that after the app is
     * uninstalled and installed again "Load from a folder" restores them
     * without downloading. Files already there with the same size are skipped.
     */
    fun exportTo(tree: Uri, onStep: (String) -> Unit = {}): Report {
        val root = DocumentFile.fromTreeUri(context, tree) ?: return Report(emptyList(), listOf("Folder not writable"))
        val existing = root.listFiles().associateBy { it.name }
        val done = ArrayList<String>()
        val failed = ArrayList<String>()
        for (spec in ModelCatalog.ALL.filter { store.isInstalled(it) }) {
            val src = store.file(spec)
            val there = existing[spec.fileName]
            if (there != null && there.length() == src.length()) { done += spec.fileName; continue }
            onStep("Copying ${spec.fileName} (${src.length() / 1_000_000} MB)")
            runCatching {
                there?.delete()
                val doc = root.createFile("application/octet-stream", spec.fileName) ?: throw IOException("cannot create ${spec.fileName}")
                context.contentResolver.openOutputStream(doc.uri, "w")!!.use { o -> src.inputStream().use { i -> i.copyTo(o, 1 shl 20) } }
                // Some providers append an extension; the importer matches exact names.
                if (doc.name != spec.fileName) doc.renameTo(spec.fileName)
            }.onSuccess { done += spec.fileName }.onFailure { failed += "${spec.fileName} (${it.message})" }
        }
        return Report(done, failed)
    }

    /** Installs one model from a single picked file. */
    fun install(spec: ModelSpec, uri: Uri) {
        val part = File(store.dir, spec.fileName + ".part")
        copy(uri, part)
        // Exported models (the profile renderer) have no published hash.
        ModelDownloader.verify(part, if (spec.sizeBytes > 0) spec.sizeBytes else -1, spec.sha256, spec.fileName)
        if (!part.renameTo(store.file(spec))) throw IOException("could not move ${spec.fileName} into place")
        File(store.dir, spec.fileName + ".emap").delete()
        store.changed()
    }

    private fun copy(uri: Uri, dest: File) {
        val input = context.contentResolver.openInputStream(uri) ?: throw IOException("cannot open file")
        input.use { i -> dest.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
    }
}
