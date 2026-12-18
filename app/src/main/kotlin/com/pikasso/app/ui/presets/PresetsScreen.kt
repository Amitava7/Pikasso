package com.pikasso.app.ui.presets

import android.graphics.BitmapFactory
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.FileDownload
import androidx.compose.material.icons.filled.FileUpload
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Star
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.pikasso.app.graph
import com.pikasso.app.ui.components.Thumbnail
import com.pikasso.core.pipeline.IdentityMode
import com.pikasso.core.pipeline.Preset
import java.util.Base64
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PresetsScreen(onEdit: (String?) -> Unit) {
    val context = LocalContext.current
    val g = context.graph
    val presets by g.presets.presets.collectAsState()
    val prefs by g.settings.prefs.collectAsState()
    var exportText by remember { mutableStateOf<String?>(null) }
    var renaming by remember { mutableStateOf<Preset?>(null) }
    var deleting by remember { mutableStateOf<Preset?>(null) }

    val importer = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        val msg = runCatching {
            val text = context.contentResolver.openInputStream(uri)!!.use { it.readBytes().toString(Charsets.UTF_8) }
            "Imported ${g.presets.import(text)} preset(s)"
        }.getOrElse { "Not a Pikasso preset: ${it.message}" }
        Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
    }
    val exporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        val text = exportText
        if (uri != null && text != null) {
            runCatching { context.contentResolver.openOutputStream(uri)!!.use { it.write(text.toByteArray()) } }
                .onSuccess { Toast.makeText(context, "Exported", Toast.LENGTH_SHORT).show() }
                .onFailure { Toast.makeText(context, "Export failed: ${it.message}", Toast.LENGTH_LONG).show() }
        }
        exportText = null
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Presets") },
                actions = {
                    IconButton(onClick = { importer.launch(arrayOf("application/json", "text/plain", "application/octet-stream")) }) {
                        Icon(Icons.Filled.FileDownload, "Import")
                    }
                    IconButton(onClick = { exportText = g.presets.exportAll(); exporter.launch("pikasso-presets.json") }, enabled = presets.isNotEmpty()) {
                        Icon(Icons.Filled.FileUpload, "Export all")
                    }
                },
            )
        },
        floatingActionButton = {
            ExtendedFloatingActionButton(onClick = { onEdit(null) }, icon = { Icon(Icons.Filled.Add, null) }, text = { Text("New preset") })
        },
    ) { pad ->
        if (presets.isEmpty()) {
            Box(Modifier.padding(pad).fillMaxSize().padding(32.dp), contentAlignment = Alignment.Center) {
                Text("No presets yet. Create one from a photo: pick how different the new face should be, try faces until you like one, then save.")
            }
            return@Scaffold
        }
        LazyColumn(Modifier.padding(pad).fillMaxSize().padding(horizontal = 16.dp)) {
            items(presets, key = { it.id }) { p ->
                var menu by remember { mutableStateOf(false) }
                Card(Modifier.fillMaxWidth().padding(vertical = 6.dp).clickable { onEdit(p.id) }) {
                    Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Thumbnail("preset:${p.id}:${p.thumbnailPng?.hashCode()}", Modifier.size(64.dp)) {
                            p.thumbnailPng?.let { b64 -> Base64.getDecoder().decode(b64).let { BitmapFactory.decodeByteArray(it, 0, it.size) } }
                        }
                        Column(Modifier.weight(1f).padding(horizontal = 12.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(p.name, style = MaterialTheme.typography.titleMedium)
                                if (prefs.defaultPresetId == p.id) Icon(Icons.Filled.Star, "Default", Modifier.padding(start = 4.dp).size(18.dp))
                            }
                            Text(summary(p), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        Box {
                            IconButton(onClick = { menu = true }) { Icon(Icons.Filled.MoreVert, "More") }
                            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                                DropdownMenuItem(text = { Text("Use for shared photos") }, onClick = {
                                    menu = false; g.settings.update { it.copy(defaultPresetId = p.id) }
                                })
                                DropdownMenuItem(text = { Text("Rename") }, onClick = { menu = false; renaming = p })
                                DropdownMenuItem(text = { Text("Export") }, onClick = {
                                    menu = false; exportText = g.presets.export(p.id); exporter.launch("${p.name}.json")
                                })
                                DropdownMenuItem(text = { Text("Delete") }, onClick = { menu = false; deleting = p })
                            }
                        }
                    }
                }
            }
        }
    }

    renaming?.let { p ->
        var name by remember(p.id) { mutableStateOf(p.name) }
        AlertDialog(
            onDismissRequest = { renaming = null },
            title = { Text("Rename preset") },
            text = { OutlinedTextField(value = name, onValueChange = { name = it.take(40) }, singleLine = true) },
            confirmButton = { TextButton(onClick = { g.presets.rename(p.id, name); renaming = null }, enabled = name.isNotBlank()) { Text("Rename") } },
            dismissButton = { TextButton(onClick = { renaming = null }) { Text("Cancel") } },
        )
    }
    deleting?.let { p ->
        AlertDialog(
            onDismissRequest = { deleting = null },
            title = { Text("Delete ${p.name}?") },
            text = { Text("Its locked identity cannot be recreated exactly unless you exported it.") },
            confirmButton = {
                TextButton(onClick = {
                    g.presets.delete(p.id)
                    if (prefs.defaultPresetId == p.id) g.settings.update { it.copy(defaultPresetId = null) }
                    deleting = null
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { deleting = null }) { Text("Cancel") } },
        )
    }
}

private fun summary(p: Preset): String {
    val s = p.settings
    val mode = if (s.identityMode == IdentityMode.SAME_FAKE) "same fake everywhere" else "own fake per person"
    val who = if (s.faces == com.pikasso.core.pipeline.FaceSelection.MINE) " · only my face" else ""
    return "${s.change.name.lowercase().replaceFirstChar { it.uppercase() }} change · ${s.difference.roundToInt()}° · seed ${s.seed} · $mode$who" + if (s.keepAge) " · keeps age" else ""
}
