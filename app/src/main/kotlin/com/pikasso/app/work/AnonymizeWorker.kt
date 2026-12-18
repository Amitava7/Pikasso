package com.pikasso.app.work

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.pikasso.app.engine.BitmapImage
import com.pikasso.app.engine.PhotoIO
import com.pikasso.app.graph
import com.pikasso.core.image.OverlayImage
import com.pikasso.core.pipeline.CancelledException
import com.pikasso.core.pipeline.FaceOutcome
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

/**
 * Processes one batch in a foreground job with a progress notification. Each
 * photo is decoded, anonymised, encoded without metadata and saved to
 * Pictures/Pikasso; progress is written to the batch file after every photo,
 * so a job that is stopped (or the process killed) picks up where it left off.
 */
class AnonymizeWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {

    override suspend fun doWork(): Result {
        val g = applicationContext.graph
        val id = inputData.getString(KEY_BATCH) ?: return Result.failure()
        val batch = g.batches.get(id) ?: return Result.failure()
        val preset = runCatching { batch.preset() }.getOrNull()
            ?: return Result.failure().also { g.batches.update(id) { it.copy(state = BatchState.FAILED, error = "Preset could not be read") } }
        g.batches.update(id) { it.copy(state = BatchState.RUNNING) }
        val prefs = g.settings.current
        val total = batch.items.size
        setForeground(info(batch.done, total, "Loading models"))
        g.log.write("batch $id: starting, $total photo(s), preset settings ${preset.settings}")

        for (item in batch.items) {
            if (isStopped) break
            if (item.status == ItemStatus.DONE || item.status == ItemStatus.FAILED) continue
            g.batches.updateItem(id, item.n) { it.copy(status = ItemStatus.RUNNING) }
            val index = (g.batches.get(id)?.done ?: 0) + 1
            setForeground(info(index - 1, total, "Photo $index of $total"))
            val t0 = SystemClock.elapsedRealtime()
            g.log.write("batch: photo $index of $total; ${g.log.memory()}")
            try {
                val updated = withContext(Dispatchers.Default) {
                    process(item, preset, prefs.maxMegapixels.toLong() * 1_000_000L, index, total)
                }
                g.batches.updateItem(id, item.n) { updated.copy(millis = SystemClock.elapsedRealtime() - t0) }
                g.log.write("batch: photo $index done in ${SystemClock.elapsedRealtime() - t0} ms")
            } catch (e: CancelledException) {
                g.log.write("batch: stopped at photo $index")
                g.batches.updateItem(id, item.n) { it.copy(status = ItemStatus.PENDING) }
                break
            } catch (e: Throwable) {
                Log.e(TAG, "photo ${item.n} failed", e)
                g.log.write("batch: photo $index FAILED: ${e.stackTraceToString().take(4000)}")
                g.batches.updateItem(id, item.n) { it.copy(status = ItemStatus.FAILED, error = e.message ?: e.javaClass.simpleName) }
            }
        }

        val final = g.batches.get(id)
        return if (isStopped || final == null || final.items.any { it.status == ItemStatus.PENDING || it.status == ItemStatus.RUNNING }) {
            g.batches.update(id) { b ->
                b.copy(state = BatchState.CANCELLED, items = b.items.map { if (it.status == ItemStatus.RUNNING) it.copy(status = ItemStatus.PENDING) else it })
            }
            Result.failure()
        } else {
            g.batches.update(id) { it.copy(state = BatchState.DONE) }
            val failed = final.items.count { it.status == ItemStatus.FAILED }
            val flagged = final.items.count { it.flagged }
            val text = buildString {
                append("${final.items.size - failed} saved to Pictures/${PhotoIO.ALBUM}")
                if (flagged > 0) append(", $flagged with blurred faces")
                if (failed > 0) append(", $failed failed")
            }
            Notifications.finished(applicationContext, Notifications.ID_JOB_DONE, "Photos anonymised", text, "anonymize")
            g.engine.releaseIfIdle()
            Result.success()
        }
    }

    private suspend fun process(item: BatchItem, preset: com.pikasso.core.pipeline.Preset, maxPixels: Long, index: Int, total: Int): BatchItem {
        val g = applicationContext.graph
        val prefs = g.settings.current
        val bitmap = PhotoIO.decode(File(item.input), maxPixels)
        try {
            val original = BitmapImage(bitmap)
            val output = OverlayImage(original)
            var lastNote = 0L
            var lastStage = ""
            g.log.write("batch: photo ${bitmap.width}x${bitmap.height} decoded")
            val result = g.engine.use { anonymizer ->
                val progress = com.pikasso.core.pipeline.ProgressListener { stage, f ->
                    if (stage != lastStage) { lastStage = stage; g.log.write("progress %3.0f%% %s".format(f * 100, stage)) }
                    setProgressAsync(workDataOf(KEY_INDEX to index, KEY_TOTAL to total, KEY_STAGE to stage, KEY_FRACTION to f))
                    val now = SystemClock.elapsedRealtime()
                    if (now - lastNote > 1000) {
                        lastNote = now
                        setForegroundAsync(info(index - 1, total, "Photo $index of $total: $stage"))
                    }
                }
                val photo = anonymizer.prepare(original, progress) { isStopped }
                anonymizer.anonymize(photo, output, preset.settings, preset.lockedEmbedding, progress, { isStopped }, owner = preset.ownerEmbedding)
            }
            // The original pixels are no longer needed: write the changed tiles into the same bitmap.
            output.applyTo(original)
            val bytes = PhotoIO.encode(bitmap, prefs.format, prefs.quality)
            val uri = PhotoIO.saveToGallery(applicationContext, bytes, prefs.format)
            val thumb = File(File(item.input).parentFile!!.parentFile, "thumb/${item.n}.jpg")
            thumb.parentFile?.mkdirs()
            val scale = 512.0 / maxOf(bitmap.width, bitmap.height)
            val small = if (scale < 1) Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).toInt().coerceAtLeast(1), (bitmap.height * scale).toInt().coerceAtLeast(1), true) else bitmap
            FileOutputStream(thumb).use { small.compress(Bitmap.CompressFormat.JPEG, 85, it) }
            if (small !== bitmap) small.recycle()
            return item.copy(
                status = ItemStatus.DONE, output = uri.toString(), thumb = thumb.path, error = null,
                faces = result.faces.map { f ->
                    FaceSummary(f.similarity, f.blurred, f.skipped, f.renderer, f.pose.yaw, f.attempts, kept(f))
                },
            )
        } finally {
            bitmap.recycle()
        }
    }

    override suspend fun getForegroundInfo(): ForegroundInfo = info(0, 0, "Starting")

    private fun info(done: Int, total: Int, text: String): ForegroundInfo {
        val cancel = WorkManager.getInstance(applicationContext).createCancelPendingIntent(id)
        val n = Notifications.progress(
            applicationContext, Notifications.CHANNEL_JOBS, "Anonymising photos", text, done, total, "anonymize", cancel,
        )
        return Notifications.foregroundInfo(Notifications.ID_JOB, n, mediaProcessing = true)
    }

    companion object {
        private const val TAG = "PikassoWorker"
        const val UNIQUE = "anonymize"
        const val KEY_BATCH = "batch"
        const val KEY_INDEX = "index"
        const val KEY_TOTAL = "total"
        const val KEY_STAGE = "stage"
        const val KEY_FRACTION = "fraction"

        /** Queues a batch; batches run one after another. */
        fun start(context: Context, batchId: String) {
            val request = OneTimeWorkRequestBuilder<AnonymizeWorker>()
                .setInputData(workDataOf(KEY_BATCH to batchId))
                .addTag(batchId)
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(UNIQUE, ExistingWorkPolicy.APPEND_OR_REPLACE, request)
        }

        fun cancel(context: Context, batchId: String) {
            WorkManager.getInstance(context).cancelAllWorkByTag(batchId)
        }
    }
}

/** What a replaced face kept from the original, for the results screen. */
internal fun kept(f: FaceOutcome): List<String> {
    val t = f.traits ?: return emptyList()
    if (f.blurred || f.skipped) return emptyList()
    return listOfNotNull(if (t.male) "man" else "woman", "beard".takeIf { t.beard }, "glasses".takeIf { t.glasses })
}
