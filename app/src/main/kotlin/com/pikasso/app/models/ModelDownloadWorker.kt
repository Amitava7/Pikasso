package com.pikasso.app.models

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.pikasso.app.graph
import com.pikasso.app.work.Notifications
import com.pikasso.core.ml.IntegrityException
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelDownloader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.coroutines.cancellation.CancellationException

/**
 * Downloads models in a foreground job so it survives leaving the app. Network
 * loss makes WorkManager retry later, and every retry resumes the .part files.
 */
class ModelDownloadWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {

    override suspend fun doWork(): Result {
        val store = applicationContext.graph.models
        val ids = inputData.getStringArray(KEY_IDS).orEmpty()
        val specs = ids.mapNotNull { ModelCatalog.byId(it) }
        setForeground(info("Preparing", 0, 0))
        var lastPush = 0L
        return try {
            withContext(Dispatchers.IO) {
                ModelDownloader(store.dir).install(
                    specs,
                    urlOverride = { store.urlOverride(it) },
                    cancelled = { isStopped },
                ) { p ->
                    val now = System.nanoTime()
                    if (now - lastPush > 500_000_000L || p.done == p.total) {
                        lastPush = now
                        setProgressAsync(workDataOf(KEY_DONE to p.done, KEY_TOTAL to p.total, KEY_LABEL to p.label))
                        setForegroundAsync(info(p.label, p.done, p.total))
                    }
                }
            }
            store.changed()
            applicationContext.graph.engine.invalidate()
            Result.success()
        } catch (e: CancellationException) {
            store.changed()
            Result.failure(workDataOf(KEY_ERROR to "Cancelled"))
        } catch (e: IntegrityException) {
            store.changed()
            Result.failure(workDataOf(KEY_ERROR to (e.message ?: "Download failed its check")))
        } catch (e: IOException) {
            store.changed()
            if (runAttemptCount < MAX_ATTEMPTS) Result.retry()
            else Result.failure(workDataOf(KEY_ERROR to (e.message ?: "Network error")))
        }
    }

    override suspend fun getForegroundInfo(): ForegroundInfo = info("Preparing", 0, 0)

    private fun info(label: String, done: Long, total: Long): ForegroundInfo {
        val pct = if (total > 0) (done * 100 / total).toInt() else 0
        val text = if (total > 0) "$label - ${done / MB} of ${total / MB} MB" else label
        val cancel = WorkManager.getInstance(applicationContext).createCancelPendingIntent(id)
        val n = Notifications.progress(
            applicationContext, Notifications.CHANNEL_DOWNLOADS, "Downloading face models", text,
            pct, if (total > 0) 100 else 0, "models", cancel,
        )
        return Notifications.foregroundInfo(Notifications.ID_DOWNLOAD, n, mediaProcessing = false)
    }

    companion object {
        const val UNIQUE = "model-download"
        const val KEY_IDS = "ids"
        const val KEY_DONE = "done"
        const val KEY_TOTAL = "total"
        const val KEY_LABEL = "label"
        const val KEY_ERROR = "error"
        private const val MAX_ATTEMPTS = 8
        private const val MB = 1_000_000L

        fun start(context: Context, ids: List<String>) {
            val request = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
                .setInputData(workDataOf(KEY_IDS to ids.toTypedArray()))
                .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build())
                .setBackoffCriteria(BackoffPolicy.LINEAR, 30, TimeUnit.SECONDS)
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(UNIQUE, ExistingWorkPolicy.REPLACE, request)
        }

        fun cancel(context: Context) {
            WorkManager.getInstance(context).cancelUniqueWork(UNIQUE)
        }
    }
}
