package com.pikasso.app.work

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.work.ForegroundInfo
import com.pikasso.app.MainActivity
import com.pikasso.app.R

object Notifications {
    const val CHANNEL_JOBS = "jobs"
    const val CHANNEL_DOWNLOADS = "downloads"
    const val CHANNEL_DONE = "done"
    const val ID_DOWNLOAD = 1001
    const val ID_JOB = 1002
    const val ID_JOB_DONE = 1003

    fun createChannels(context: Context) {
        val nm = context.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannels(
            listOf(
                NotificationChannel(CHANNEL_JOBS, context.getString(R.string.channel_jobs), NotificationManager.IMPORTANCE_LOW),
                NotificationChannel(CHANNEL_DOWNLOADS, context.getString(R.string.channel_downloads), NotificationManager.IMPORTANCE_LOW),
                NotificationChannel(CHANNEL_DONE, context.getString(R.string.channel_done), NotificationManager.IMPORTANCE_DEFAULT),
            ),
        )
    }

    fun openApp(context: Context, destination: String): PendingIntent {
        val intent = Intent(context, MainActivity::class.java)
            .setFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            .putExtra(MainActivity.EXTRA_DESTINATION, destination)
        return PendingIntent.getActivity(context, destination.hashCode(), intent, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
    }

    fun progress(
        context: Context, channel: String, title: String, text: String,
        done: Int, total: Int, destination: String, cancel: PendingIntent?,
    ) = NotificationCompat.Builder(context, channel)
        .setSmallIcon(android.R.drawable.stat_sys_download)
        .setContentTitle(title)
        .setContentText(text)
        .setOnlyAlertOnce(true)
        .setOngoing(true)
        .setSilent(true)
        .setProgress(total, done, total <= 0)
        .setContentIntent(openApp(context, destination))
        .apply { if (cancel != null) addAction(android.R.drawable.ic_menu_close_clear_cancel, "Cancel", cancel) }
        .build()

    fun foregroundInfo(id: Int, notification: android.app.Notification, mediaProcessing: Boolean): ForegroundInfo {
        val type = if (mediaProcessing && Build.VERSION.SDK_INT >= 35) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
        } else {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        }
        return ForegroundInfo(id, notification, type)
    }

    fun finished(context: Context, id: Int, title: String, text: String, destination: String) {
        val n = NotificationCompat.Builder(context, CHANNEL_DONE)
            .setSmallIcon(android.R.drawable.stat_sys_download_done)
            .setContentTitle(title)
            .setContentText(text)
            .setAutoCancel(true)
            .setContentIntent(openApp(context, destination))
            .build()
        runCatching { context.getSystemService(NotificationManager::class.java).notify(id, n) }
    }
}
