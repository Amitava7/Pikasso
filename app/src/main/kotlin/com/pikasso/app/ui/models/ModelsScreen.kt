package com.pikasso.app.ui.models

import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Save
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.work.WorkInfo
import androidx.work.WorkManager
import com.pikasso.app.graph
import com.pikasso.app.models.FolderImporter
import com.pikasso.app.models.ModelDownloadWorker
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelSource
import com.pikasso.core.ml.ModelSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * First-run setup and the model manager in Settings: one download for
 * everything (resumable, in the background), or a folder to copy from.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelsScreen(firstRun: Boolean, onBack: (() -> Unit)?, onReady: () -> Unit) {
    val context = LocalContext.current
    val g = context.graph
    val store = g.models
    val version by store.version.collectAsState()
    val chosen by g.engine.sessions.chosen.collectAsState()
    val infos by WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(ModelDownloadWorker.UNIQUE).collectAsState(emptyList())
    val work = infos.firstOrNull()
    val running = work?.state == WorkInfo.State.RUNNING || work?.state == WorkInfo.State.ENQUEUED
    val scope = rememberCoroutineScope()
    var importing by remember { mutableStateOf<String?>(null) }
    var pendingSpec by remember { mutableStateOf<ModelSpec?>(null) }

    @Suppress("UNUSED_VARIABLE") val refresh = version // recompose when files change
    val missing = store.missingRequired()
    val toFetch = store.downloadSet().filter { !store.isInstalled(it) }

    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            importing = "Looking for models"
            val report = withContext(Dispatchers.IO) { FolderImporter(context, store).importFolder(uri) { step -> importing = step } }
            importing = null
            g.engine.invalidate()
            Toast.makeText(context, report.summary, Toast.LENGTH_LONG).show()
        }
    }
    val backupPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            importing = "Backing up models"
            g.log.write("models: backing up to a folder")
            val report = withContext(Dispatchers.IO) { FolderImporter(context, store).exportTo(uri) { step -> importing = step } }
            importing = null
            g.log.write("models: backup ${report.imported.size} file(s), problems ${report.failed}")
            Toast.makeText(
                context,
                if (report.failed.isEmpty()) "Models backed up (${report.imported.size} files). After reinstalling, use Load from a folder."
                else "Backup problems: ${report.failed.joinToString()}",
                Toast.LENGTH_LONG,
            ).show()
        }
    }
    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        val spec = pendingSpec
        pendingSpec = null
        if (uri == null || spec == null) return@rememberLauncherForActivityResult
        scope.launch {
            importing = "Copying ${spec.fileName}"
            val result = withContext(Dispatchers.IO) { runCatching { FolderImporter(context, store).install(spec, uri) } }
            importing = null
            g.engine.invalidate()
            Toast.makeText(context, result.fold({ "Installed ${spec.fileName}" }, { "Not installed: ${it.message}" }), Toast.LENGTH_LONG).show()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(if (firstRun) "Welcome to Pikasso" else "Models") },
                navigationIcon = { if (onBack != null) IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
            )
        },
    ) { pad ->
        Column(Modifier.padding(pad).fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
            if (firstRun) {
                Text(
                    "Pikasso replaces every face in your photos with a realistic person who does not exist. " +
                        "All processing happens on this phone: no accounts, no analytics, no uploads.",
                    style = MaterialTheme.typography.bodyLarge,
                )
                Text(
                    "It needs about 2.3 GB of face models, downloaded once. After that the app works offline. " +
                        "You can also copy the files to the phone and load them from a folder.",
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(vertical = 12.dp),
                )
            }
            Card(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
                Column(Modifier.padding(16.dp)) {
                    val bytes = store.bytesToFetch(toFetch)
                    if (missing.isEmpty() && toFetch.isEmpty()) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Filled.CheckCircle, null, tint = MaterialTheme.colorScheme.primary)
                            Text("  All models installed", style = MaterialTheme.typography.titleMedium)
                        }
                    } else {
                        Text(
                            if (missing.isEmpty()) "Required models installed. Optional: ${toFetch.size} more (%.0f MB)".format(bytes / 1e6)
                            else "${missing.size} required model(s) missing · %.2f GB to download".format(bytes / 1e9),
                            style = MaterialTheme.typography.titleMedium,
                        )
                    }
                    if (running) {
                        val done = work?.progress?.getLong(ModelDownloadWorker.KEY_DONE, 0) ?: 0
                        val total = work?.progress?.getLong(ModelDownloadWorker.KEY_TOTAL, 0) ?: 0
                        val label = work?.progress?.getString(ModelDownloadWorker.KEY_LABEL) ?: "Waiting for network"
                        LinearProgressIndicator(
                            progress = { if (total > 0) done.toFloat() / total else 0f },
                            modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
                        )
                        Text(if (total > 0) "$label · %.0f / %.0f MB".format(done / 1e6, total / 1e6) else label, style = MaterialTheme.typography.bodySmall)
                        TextButton(onClick = { ModelDownloadWorker.cancel(context) }) { Text("Pause") }
                        Text("Paused or interrupted downloads continue where they stopped.", style = MaterialTheme.typography.bodySmall)
                    } else {
                        work?.takeIf { it.state == WorkInfo.State.FAILED }?.outputData?.getString(ModelDownloadWorker.KEY_ERROR)?.let {
                            Text("Last download stopped: $it", color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                        }
                        if (toFetch.isNotEmpty()) {
                            Button(onClick = { ModelDownloadWorker.start(context, toFetch.map { it.id }) }, modifier = Modifier.fillMaxWidth().padding(top = 8.dp)) {
                                Icon(Icons.Filled.CloudDownload, null)
                                Text(if (store.bytesToFetch(toFetch) < store.totalSize(toFetch)) "  Resume download" else "  Download")
                            }
                        }
                    }
                    OutlinedButton(onClick = { folderPicker.launch(null) }, enabled = importing == null && !running, modifier = Modifier.fillMaxWidth()) {
                        Icon(Icons.Filled.FolderOpen, null)
                        Text("  Load from a folder")
                    }
                    if (missing.isEmpty()) {
                        OutlinedButton(onClick = { backupPicker.launch(null) }, enabled = importing == null && !running, modifier = Modifier.fillMaxWidth()) {
                            Icon(Icons.Filled.Save, null)
                            Text("  Back up models to a folder")
                        }
                        Text(
                            "Models live inside the app and are removed if you uninstall it. Keep a copy in a folder " +
                                "(for example Download/Pikasso models) and restore it with Load from a folder, no download needed.",
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                    importing?.let {
                        LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 8.dp))
                        Text(it, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
            if (firstRun && missing.isEmpty()) {
                Button(onClick = onReady, modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp)) { Text("Continue") }
            }

            Text("Files", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 16.dp, bottom = 4.dp))
            ModelCatalog.ALL.forEach { spec ->
                val installed = store.isInstalled(spec)
                Card(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                    Column(Modifier.padding(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text(spec.fileName, style = MaterialTheme.typography.titleSmall)
                                Text(
                                    spec.description + (if (spec.required) "" else " (optional)"),
                                    style = MaterialTheme.typography.bodySmall,
                                )
                            }
                            Text(
                                when {
                                    installed -> "installed" + (chosen[spec.id]?.let { " · $it" } ?: "")
                                    spec.sizeBytes > 0 -> "%.0f MB".format(spec.sizeBytes / 1e6)
                                    else -> "not installed"
                                },
                                style = MaterialTheme.typography.labelMedium,
                            )
                        }
                        Text(spec.licence, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        if (spec.source is ModelSource.Exported && !installed) {
                            Text(
                                "No public download: create it on a computer with ${(spec.source as ModelSource.Exported).tool} and load it here.",
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                        Row {
                            TextButton(onClick = { pendingSpec = spec; filePicker.launch(arrayOf("*/*")) }, enabled = importing == null) { Text("Import file") }
                            if (installed) TextButton(onClick = { store.delete(spec); g.engine.invalidate() }) { Text("Delete") }
                        }
                    }
                }
            }
        }
    }
}
