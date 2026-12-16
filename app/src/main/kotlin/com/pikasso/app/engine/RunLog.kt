package com.pikasso.app.engine

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import com.pikasso.app.BuildConfig
import com.pikasso.core.Diagnostics
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * The app's diagnostic log: everything the pipeline reports (each stage, each
 * candidate face with its timings, every model load and backend test) plus the
 * app's own events, timestamped. Kept in a file so it survives a crash or the
 * app being killed, and shown live on screen. It holds no photos, no faces and
 * no identities; the user exports it themselves when asking for help.
 */
class RunLog(private val context: Context) {

    private val dir = File(context.filesDir, "logs").apply { mkdirs() }
    val file = File(dir, "pikasso.log")
    private val previous = File(dir, "pikasso.1.log")
    private val stamp = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
    private val lock = Any()

    private val _lines = MutableStateFlow<List<String>>(emptyList())
    /** The most recent lines, for the on-screen log. */
    val lines: StateFlow<List<String>> = _lines.asStateFlow()

    private val sink = Diagnostics.Sink { write(it) }

    fun start() {
        Diagnostics.add(sink)
        write("---- app started: ${header()}")
    }

    fun write(message: String) {
        val text = "${stamp.format(Date())} $message"
        synchronized(lock) {
            runCatching {
                if (file.length() > MAX_BYTES) {
                    previous.delete()
                    file.renameTo(previous)
                }
                file.appendText(text + "\n")
            }
            val now = _lines.value
            _lines.value = (if (now.size >= SCREEN_LINES) now.drop(now.size - SCREEN_LINES + 1) else now) + text.split('\n')
        }
    }

    /** Memory as the log should show it: the app's own heap and native use, and what the phone has left. */
    fun memory(): String {
        val am = context.getSystemService(ActivityManager::class.java)
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val rt = Runtime.getRuntime()
        return "memory: java ${(rt.totalMemory() - rt.freeMemory()) / MB} MB, native ${Debug.getNativeHeapAllocatedSize() / MB} MB, " +
            "phone free ${mi.availMem / MB} of ${mi.totalMem / MB} MB${if (mi.lowMemory) " (LOW)" else ""}"
    }

    fun header(): String =
        "Pikasso ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}, ${BuildConfig.FLAVOR}), " +
            "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}), " +
            "SoC ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}, ${Runtime.getRuntime().availableProcessors()} cores; ${memory()}"

    /** The whole log (previous file first), for export. */
    fun text(): String = synchronized(lock) {
        buildString {
            append("Pikasso diagnostic log, exported ${Date()}\n${header()}\n\n")
            if (previous.isFile) append(previous.readText())
            if (file.isFile) append(file.readText())
        }
    }

    fun clear() = synchronized(lock) {
        previous.delete()
        file.delete()
        _lines.value = emptyList()
        write("---- log cleared: ${header()}")
    }

    companion object {
        private const val MB = 1024 * 1024
        private const val MAX_BYTES = 2L * MB
        private const val SCREEN_LINES = 400
    }
}
