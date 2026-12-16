package com.pikasso.app.ui.settings

import android.widget.Toast
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.pikasso.app.BuildConfig
import com.pikasso.app.data.BackendMode
import com.pikasso.app.data.OutputFormat
import com.pikasso.app.graph
import com.pikasso.app.ui.components.Choice
import com.pikasso.app.ui.components.Section
import com.pikasso.app.ui.components.SliderRow
import com.pikasso.app.ui.components.SwitchRow
import com.pikasso.app.work.BatchState
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(onModels: () -> Unit) {
    val context = LocalContext.current
    val g = context.graph
    val prefs by g.settings.prefs.collectAsState()
    val presets by g.presets.presets.collectAsState()
    val chosen by g.engine.sessions.chosen.collectAsState()
    val modelsVersion by g.models.version.collectAsState()

    Scaffold(topBar = { TopAppBar(title = { Text("Settings") }) }) { pad ->
        Column(Modifier.padding(pad).fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp)) {
            Section("Models") {
                @Suppress("UNUSED_VARIABLE") val v = modelsVersion
                val missing = g.models.missingRequired()
                Row(Modifier.fillMaxWidth().clickable(onClick = onModels).padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("Model manager", style = MaterialTheme.typography.bodyLarge)
                        Text(
                            if (missing.isEmpty()) "All required models installed" else "${missing.size} required model(s) missing",
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                    Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null)
                }
            }

            Section("Processing hardware") {
                Choice(
                    listOf(BackendMode.AUTO to "NPU / GPU (checked)", BackendMode.CPU to "CPU only"),
                    prefs.backend,
                    { mode -> g.settings.update { it.copy(backend = mode) }; g.engine.invalidate() },
                )
                Text(
                    "Each model is tried on the fastest hardware first (${if (BuildConfig.BACKEND_FLAVOR == "qnn") "Hexagon NPU via QNN, then " else ""}NNAPI, GPU via WebGPU, XNNPACK) " +
                        "and only kept there if its output matches the CPU's. CPU only is slower but always exact.",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(top = 8.dp),
                )
                if (chosen.isNotEmpty()) {
                    Text(
                        chosen.entries.joinToString("\n") { (k, v) -> "$k: $v" },
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.padding(top = 8.dp),
                    )
                }
                TextButton(onClick = {
                    g.engine.sessions.reset(); g.engine.invalidate()
                    Toast.makeText(context, "Hardware will be re-checked on the next run", Toast.LENGTH_SHORT).show()
                }) { Text("Re-check hardware") }
            }

            Section("Saved photos") {
                Choice(
                    listOf(OutputFormat.JPEG to "JPEG", OutputFormat.PNG to "PNG", OutputFormat.WEBP to "WebP"),
                    prefs.format, { f -> g.settings.update { it.copy(format = f) } },
                )
                if (prefs.format != OutputFormat.PNG) {
                    SliderRow(
                        "Quality", prefs.quality.toFloat(), 50f..100f,
                        { if (prefs.format == OutputFormat.WEBP && it >= 100f) "lossless" else it.roundToInt().toString() },
                        onCommit = { q -> g.settings.update { it.copy(quality = q.roundToInt()) } },
                    )
                }
                Text("Largest size", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp, bottom = 4.dp))
                Choice(
                    listOf(0 to "Full", 50 to "50 MP", 24 to "24 MP", 12 to "12 MP"),
                    prefs.maxMegapixels, { mp -> g.settings.update { it.copy(maxMegapixels = mp) } },
                )
                Text(
                    "Saved to Pictures/Pikasso. EXIF, GPS, camera details, timestamps, XMP and embedded thumbnails are always removed.",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(top = 8.dp),
                )
            }

            Section("Photos shared to Pikasso") {
                var open by remember { mutableStateOf(false) }
                Text("Default preset", style = MaterialTheme.typography.labelLarge)
                Box {
                    OutlinedButton(onClick = { open = true }, modifier = Modifier.fillMaxWidth()) {
                        Text(presets.firstOrNull { it.id == prefs.defaultPresetId }?.name ?: "None", modifier = Modifier.weight(1f))
                        Icon(Icons.Filled.ArrowDropDown, null)
                    }
                    DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
                        DropdownMenuItem(text = { Text("None") }, onClick = { g.settings.update { it.copy(defaultPresetId = null) }; open = false })
                        presets.forEach { p ->
                            DropdownMenuItem(text = { Text(p.name) }, onClick = { g.settings.update { it.copy(defaultPresetId = p.id) }; open = false })
                        }
                    }
                }
                SwitchRow(
                    "Start automatically", prefs.autoProcessShared, { v -> g.settings.update { it.copy(autoProcessShared = v) } },
                    help = "Photos shared from the gallery or camera are anonymised with the default preset straight away.",
                )
            }

            Section("Privacy") {
                Text(
                    "Everything runs on this phone. Pikasso has no analytics, no crash reporting and no account. " +
                        "The network is used only to download models, and never again once they are installed. " +
                        "Copies of your originals stay in private app storage for the before/after view and are deleted when you clear a job (at the latest after three days). " +
                        "App data is excluded from cloud backup.",
                    style = MaterialTheme.typography.bodySmall,
                )
                TextButton(onClick = {
                    g.batches.batches.value.filter { it.state != BatchState.RUNNING && it.state != BatchState.QUEUED }.forEach { g.batches.delete(it.id) }
                    Toast.makeText(context, "Finished jobs and their copies deleted", Toast.LENGTH_SHORT).show()
                }) { Text("Delete finished jobs now") }
            }

            Section("Diagnostics") {
                Text(
                    "A log of what the app does: each step, each candidate face with its timings, every model load and " +
                        "hardware test, memory and errors. No photos or faces are in it. Save or share it when something goes wrong.",
                    style = MaterialTheme.typography.bodySmall,
                )
                LogPanel(initiallyOpen = false, height = 360)
                TextButton(onClick = { g.log.clear() }) { Text("Clear log") }
            }
            Section("About") {
                Text("Pikasso ${BuildConfig.VERSION_NAME} (${BuildConfig.BACKEND_FLAVOR} build)", style = MaterialTheme.typography.bodyMedium)
                Text(
                    "InSwapper, the InsightFace models, CodeFormer and GPEN are licensed for non-commercial use only. " +
                        "See the model manager for each file's licence.",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(top = 4.dp, bottom = 8.dp),
                )
            }
        }
    }
}
