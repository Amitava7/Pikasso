package com.pikasso.app.ui.anonymize

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.ImageDecoder
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Flag
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import com.pikasso.app.ui.components.LogPanel
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.pikasso.app.engine.PhotoIO
import com.pikasso.app.ui.components.ScoreBadge
import com.pikasso.app.ui.components.Thumbnail
import com.pikasso.app.ui.components.scoreColor
import com.pikasso.app.work.Batch
import com.pikasso.app.work.BatchState
import com.pikasso.app.work.ItemStatus
import java.io.File
import java.text.DateFormat
import java.util.Date

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun AnonymizeScreen(vm: AnonymizeViewModel, onOpen: (batchId: String, n: Int) -> Unit, onNewPreset: () -> Unit) {
    val context = LocalContext.current
    val batches by vm.batches.collectAsState()
    val presets by vm.presets.collectAsState()
    val selected by vm.selectedPreset.collectAsState()
    val copying by vm.copying.collectAsState()
    val progress by vm.progress.collectAsState()
    val draft = batches.firstOrNull { it.state == BatchState.DRAFT }
    val history = batches.filter { it.state != BatchState.DRAFT }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(MAX_PICK)) { uris -> vm.addPhotos(uris) }
    val notifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { vm.start() }
    fun start() {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else vm.start()
    }

    Scaffold(topBar = { TopAppBar(title = { Text("Anonymise photos") }) }) { pad ->
        LazyColumn(Modifier.padding(pad).fillMaxSize().padding(horizontal = 16.dp)) {
            item {
                Card(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
                    Column(Modifier.padding(16.dp)) {
                        if (presets.isEmpty()) {
                            Text("Create a preset first: it decides what the new faces look like.")
                            Button(onClick = onNewPreset, modifier = Modifier.padding(top = 8.dp)) { Text("Set up a preset") }
                            return@Card
                        }
                        Text("Preset", style = MaterialTheme.typography.labelLarge)
                        var open by remember { mutableStateOf(false) }
                        Box {
                            OutlinedButton(onClick = { open = true }, modifier = Modifier.fillMaxWidth()) {
                                Text(presets.firstOrNull { it.id == selected }?.name ?: "Choose a preset", modifier = Modifier.weight(1f))
                                Icon(Icons.Filled.ArrowDropDown, null)
                            }
                            DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
                                presets.forEach { p ->
                                    DropdownMenuItem(text = { Text(p.name) }, onClick = { vm.selectPreset(p.id); open = false })
                                }
                            }
                        }
                        Row(Modifier.padding(top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                            OutlinedButton(onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }) {
                                Icon(Icons.Filled.AddPhotoAlternate, null)
                                Text("  Add photos")
                            }
                            Text(
                                if (copying) "  Adding..." else "  ${draft?.items?.size ?: 0} selected",
                                style = MaterialTheme.typography.bodyMedium,
                            )
                        }
                        if (draft != null && draft.items.isNotEmpty()) {
                            FlowRow(Modifier.padding(vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                draft.items.forEach { item ->
                                    Box(Modifier.size(72.dp)) {
                                        Thumbnail("in:${item.input}", Modifier.fillMaxSize()) {
                                            PhotoIO.thumbnail(ImageDecoder.createSource(File(item.input)), 256)
                                        }
                                        IconButton(onClick = { vm.remove(item) }, modifier = Modifier.align(Alignment.TopEnd).size(28.dp)) {
                                            Icon(Icons.Filled.Close, "Remove", tint = Color.White)
                                        }
                                    }
                                }
                            }
                            Button(onClick = ::start, enabled = selected != null && !copying, modifier = Modifier.fillMaxWidth()) {
                                Text("Anonymise ${draft.items.size} photo${if (draft.items.size == 1) "" else "s"}")
                            }
                        }
                        Text(
                            "Results are saved to Pictures/${PhotoIO.ALBUM} with all metadata removed. Your originals are not changed.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(top = 8.dp),
                        )
                    }
                }
            }
            items(history, key = { it.id }) { b -> BatchCard(b, progress.takeIf { b.state == BatchState.RUNNING }, vm, onOpen) }
            item { LogPanel(Modifier.padding(vertical = 8.dp), initiallyOpen = history.any { it.state == BatchState.RUNNING }) }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun BatchCard(b: Batch, progress: JobProgress?, vm: AnonymizeViewModel, onOpen: (String, Int) -> Unit) {
    val context = LocalContext.current
    Card(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        Column(Modifier.padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(b.presetName ?: "Job", style = MaterialTheme.typography.titleMedium)
                    Text(
                        "${DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT).format(Date(b.created))} · ${stateLabel(b)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                if (b.items.any { it.output != null }) {
                    IconButton(onClick = { vm.shareIntent(b)?.let(context::startActivity) }) { Icon(Icons.Filled.Share, "Share all") }
                }
            }
            if (b.state == BatchState.RUNNING || b.state == BatchState.QUEUED) {
                val p = progress
                val fraction = if (p != null && p.total > 0) ((p.index - 1) + p.fraction) / p.total else b.done.toFloat() / b.items.size.coerceAtLeast(1)
                LinearProgressIndicator(progress = { fraction.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp))
                if (p != null) Text("Photo ${p.index} of ${p.total}: ${p.stage}", style = MaterialTheme.typography.bodySmall)
            }
            FlowRow(Modifier.padding(vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                b.items.forEach { item ->
                    Box(Modifier.size(96.dp).clickable(enabled = item.status == ItemStatus.DONE) { onOpen(b.id, item.n) }) {
                        val thumb = item.thumb
                        Thumbnail("out:${b.id}:${item.n}:${item.status}", Modifier.fillMaxSize()) {
                            if (thumb != null) PhotoIO.thumbnail(ImageDecoder.createSource(File(thumb)), 256)
                            else PhotoIO.thumbnail(ImageDecoder.createSource(File(item.input)), 256)
                        }
                        when (item.status) {
                            ItemStatus.DONE -> {
                                val worst = item.worst
                                ScoreBadge(
                                    when {
                                        item.flagged -> "blurred"
                                        worst == null -> "no faces"
                                        else -> "%.2f".format(worst)
                                    },
                                    scoreColor(worst, item.flagged),
                                    Modifier.align(Alignment.BottomStart).padding(4.dp),
                                )
                                if (item.flagged) Icon(Icons.Filled.Flag, "Flagged", tint = Color(0xFFFFC107), modifier = Modifier.align(Alignment.TopEnd).padding(4.dp))
                            }
                            ItemStatus.FAILED -> ScoreBadge("failed", Color(0xFFD64545), Modifier.align(Alignment.BottomStart).padding(4.dp))
                            ItemStatus.RUNNING -> ScoreBadge("working", Color(0xFF3A6EA5), Modifier.align(Alignment.BottomStart).padding(4.dp))
                            ItemStatus.PENDING -> Unit
                        }
                    }
                }
            }
            if (b.items.any { it.flagged }) {
                Text(
                    "Flagged photos have a face that could not be replaced safely; it was blurred instead.",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            Row {
                when (b.state) {
                    BatchState.RUNNING, BatchState.QUEUED -> TextButton(onClick = { vm.cancel(b) }) { Text("Cancel") }
                    BatchState.CANCELLED, BatchState.FAILED -> TextButton(onClick = { vm.resume(b) }) { Text("Resume") }
                    else -> Unit
                }
                TextButton(onClick = { vm.clear(b) }) { Text("Clear") }
            }
        }
    }
}

private fun stateLabel(b: Batch) = when (b.state) {
    BatchState.QUEUED -> "waiting"
    BatchState.RUNNING -> "${b.done} of ${b.items.size} done"
    BatchState.DONE -> "${b.items.count { it.status == ItemStatus.DONE }} saved" +
        (b.items.count { it.status == ItemStatus.FAILED }.takeIf { it > 0 }?.let { ", $it failed" } ?: "")
    BatchState.CANCELLED -> "stopped after ${b.done} of ${b.items.size}"
    BatchState.FAILED -> "failed: ${b.error ?: ""}"
    BatchState.DRAFT -> "not started"
}

private const val MAX_PICK = 100
