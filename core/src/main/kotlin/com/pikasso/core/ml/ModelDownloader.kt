package com.pikasso.core.ml

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.zip.ZipFile
import kotlin.coroutines.cancellation.CancellationException

/** A file that failed its size or SHA-256 check; retrying the same source will not help. */
class IntegrityException(message: String) : IOException(message)

/**
 * Downloads model files with resume: bytes go to `<name>.part`, an interrupted
 * download continues with an HTTP Range request, and the file gets its final
 * name only after its size and SHA-256 match the catalog. InsightFace models
 * come inside one zip, which is fetched once, checked, unpacked and deleted.
 *
 * This is the only code in Pikasso that opens network connections. It is
 * plain JVM code, so the desktop tools (`./gradlew :core:fetchModels`) and
 * the app share it.
 */
class ModelDownloader(
    private val dir: File,
    private val connect: (url: String, offset: Long) -> HttpURLConnection = ::openConnection,
) {
    data class Progress(val done: Long, val total: Long, val label: String)

    /** One file to fetch: a model, or an archive several models come out of. */
    data class Task(
        val label: String,
        val url: String,
        val dest: File,
        val size: Long,
        val sha256: String?,
        /** Models to unpack from this file when it is an archive. */
        val entries: List<Pair<ModelSpec, String>> = emptyList(),
    ) {
        fun partBytes(): Long = when {
            dest.isFile -> size.coerceAtLeast(0)
            else -> File(dest.path + ".part").takeIf { it.isFile }?.length() ?: 0L
        }
    }

    fun install(
        specs: List<ModelSpec>,
        urlOverride: (ModelSpec) -> String? = { null },
        cancelled: () -> Boolean = { false },
        progress: (Progress) -> Unit = {},
    ) {
        dir.mkdirs()
        val tasks = plan(dir, specs.filter { !File(dir, it.fileName).isFile }, urlOverride)
        val total = tasks.sumOf { it.size.coerceAtLeast(0) }
        var before = 0L
        for (task in tasks) {
            if (cancelled()) throw CancellationException("cancelled")
            fetch(task, cancelled) { got -> progress(Progress(before + got, total, task.label)) }
            if (task.entries.isNotEmpty()) {
                progress(Progress(before + task.size, total, "Unpacking ${task.label}"))
                unpack(task.dest, task.entries)
                task.dest.delete()
            }
            before += task.size.coerceAtLeast(0)
        }
        progress(Progress(total, total, "Done"))
    }

    /** Downloads one file to [Task.dest], resuming a previous partial download. */
    fun fetch(task: Task, cancelled: () -> Boolean = { false }, onBytes: (Long) -> Unit = {}) {
        if (task.dest.isFile) return
        val part = File(task.dest.path + ".part")
        var have = if (part.isFile) part.length() else 0L
        if (task.size > 0 && have > task.size) {
            part.delete(); have = 0
        }
        if (task.size <= 0 || have < task.size) {
            val conn = connect(task.url, have)
            try {
                val code = conn.responseCode
                val append = when {
                    code == HttpURLConnection.HTTP_PARTIAL && have > 0 && contentRangeStart(conn) == have -> true
                    code == HttpURLConnection.HTTP_OK || code == HttpURLConnection.HTTP_PARTIAL -> false
                    code == 416 && task.size > 0 && have == task.size -> null // already complete
                    code == 416 -> {
                        part.delete()
                        throw IOException("server refused to resume ${task.label}; restarting")
                    }
                    else -> throw IOException("HTTP $code for ${task.label}")
                }
                if (append != null) {
                    if (!append) have = 0
                    conn.inputStream.use { input ->
                        FileOutputStream(part, append).use { out -> copy(input, out, have, cancelled, onBytes) }
                    }
                }
            } finally {
                conn.disconnect()
            }
        }
        // A connection that ended early keeps its .part for the next attempt to resume.
        if (task.size > 0 && part.length() < task.size) {
            throw IOException("connection closed after ${part.length()} of ${task.size} bytes of ${task.label}")
        }
        verify(part, task.size, task.sha256, task.label)
        if (!part.renameTo(task.dest)) throw IOException("could not move ${task.label} into place")
    }

    private fun copy(input: InputStream, out: FileOutputStream, start: Long, cancelled: () -> Boolean, onBytes: (Long) -> Unit) {
        val buf = ByteArray(1 shl 20)
        var got = start
        var lastReport = 0L
        while (true) {
            if (cancelled()) throw CancellationException("cancelled")
            val n = input.read(buf)
            if (n < 0) break
            out.write(buf, 0, n)
            got += n
            val now = System.nanoTime()
            if (now - lastReport > 250_000_000L) {
                lastReport = now
                onBytes(got)
            }
        }
        out.fd.sync()
        onBytes(got)
    }

    /** Unpacks [entries] from a checked archive. Output names come from the catalog, never from the zip. */
    fun unpack(archive: File, entries: List<Pair<ModelSpec, String>>) {
        ZipFile(archive).use { zip ->
            for ((spec, entryName) in entries) {
                val dest = File(dir, spec.fileName)
                if (dest.isFile) continue
                val entry = zip.entries().asSequence().firstOrNull { e ->
                    !e.isDirectory && (e.name == entryName || e.name.endsWith("/$entryName"))
                } ?: throw IntegrityException("${archive.name} has no $entryName")
                val part = File(dest.path + ".part")
                zip.getInputStream(entry).use { input -> FileOutputStream(part).use { input.copyTo(it, 1 shl 20) } }
                verify(part, spec.sizeBytes, spec.sha256, spec.fileName)
                if (!part.renameTo(dest)) throw IOException("could not move ${spec.fileName} into place")
            }
        }
    }

    companion object {
        private const val USER_AGENT = "Pikasso/1.0 (on-device face anonymiser; model download)"

        /** Groups [specs] into downloads: one per directly served model, one per archive. */
        fun plan(dir: File, specs: List<ModelSpec>, urlOverride: (ModelSpec) -> String?): List<Task> {
            val tasks = ArrayList<Task>()
            val archives = LinkedHashMap<ArchiveSpec, MutableList<Pair<ModelSpec, String>>>()
            for (s in specs) {
                val override = urlOverride(s)
                when {
                    // A user-supplied URL replaces the catalog source; its file cannot be checked against our hash.
                    override != null -> tasks += Task(s.fileName, override, File(dir, s.fileName), -1, null)
                    s.source is ModelSource.Url -> tasks += Task(
                        s.fileName, (s.source as ModelSource.Url).url, File(dir, s.fileName), s.sizeBytes, s.sha256,
                    )
                    s.source is ModelSource.ZipEntry -> {
                        val z = s.source as ModelSource.ZipEntry
                        archives.getOrPut(z.archive) { ArrayList() } += s to z.entry
                    }
                    else -> Unit // exported models are imported from a folder
                }
            }
            for ((a, entries) in archives) {
                tasks.add(0, Task("${a.id}.zip", a.url, File(dir, "${a.id}.zip"), a.sizeBytes, a.sha256, entries))
            }
            return tasks
        }

        fun verify(file: File, size: Long, sha256: String?, label: String) {
            if (size > 0 && file.length() != size) {
                val got = file.length()
                file.delete()
                throw IntegrityException("$label: expected $size bytes, got $got")
            }
            if (sha256 != null) {
                val got = sha256(file)
                if (!got.equals(sha256, ignoreCase = true)) {
                    file.delete()
                    throw IntegrityException("$label: checksum mismatch")
                }
            }
        }

        fun sha256(file: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(1 shl 20)
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }

        private fun contentRangeStart(conn: HttpURLConnection): Long? =
            conn.getHeaderField("Content-Range")?.let { Regex("""bytes (\d+)-""").find(it)?.groupValues?.get(1)?.toLongOrNull() }

        fun openConnection(url: String, offset: Long): HttpURLConnection {
            val conn = URL(url).openConnection() as HttpURLConnection
            require(conn.url.protocol == "https") { "models are only downloaded over HTTPS" }
            conn.connectTimeout = 30_000
            conn.readTimeout = 60_000
            conn.instanceFollowRedirects = true
            conn.setRequestProperty("User-Agent", USER_AGENT)
            conn.setRequestProperty("Accept-Encoding", "identity")
            if (offset > 0) conn.setRequestProperty("Range", "bytes=$offset-")
            return conn
        }
    }
}
