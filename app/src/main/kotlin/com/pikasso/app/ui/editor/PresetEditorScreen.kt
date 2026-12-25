package com.pikasso.app.ui.editor

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.filled.Casino
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import com.pikasso.app.ui.components.LogPanel
import androidx.compose.material3.OutlinedButton
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.pikasso.app.graph
import com.pikasso.app.ui.components.Choice
import com.pikasso.app.ui.components.CompareImage
import com.pikasso.app.ui.components.ExpandableSection
import com.pikasso.app.ui.components.ScoreBadge
import com.pikasso.app.ui.components.Section
import com.pikasso.app.ui.components.SliderRow
import com.pikasso.app.ui.components.SwitchRow
import com.pikasso.app.ui.components.scoreColor
import com.pikasso.app.ui.components.scoreLabel
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.app.work.kept
import com.pikasso.core.pipeline.BlurReason
import com.pikasso.core.pipeline.FaceOutcome
import com.pikasso.core.pipeline.ChangeLevel
import com.pikasso.core.pipeline.FaceSelection
import com.pikasso.core.pipeline.IdentityMode
import com.pikasso.core.restore.RestorerKind
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun PresetEditorScreen(vm: PresetEditorViewModel, onBack: (() -> Unit)?, onSaved: () -> Unit) {
    val s by vm.state.collectAsState()
    val context = LocalContext.current
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let(vm::pickPhoto) }
    fun pick() = picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    var askName by remember { mutableStateOf(false) }
    LaunchedEffect(s.saved) {
        if (s.saved) {
            vm.consumeSaved()
            onSaved()
        }
    }
    val models = context.graph.models
    val realism = s.settings.realism

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(if (s.presetId == null) "Set up a preset" else "Edit ${s.name}") },
                navigationIcon = {
                    if (onBack != null) IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") }
                },
            )
        },
    ) { pad ->
        Column(
            Modifier.padding(pad).fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
        ) {
            // ---- photo ----
            val before = s.before
            if (before == null) {
                Card(Modifier.fillMaxWidth().height(260.dp).padding(vertical = 8.dp)) {
                    Column(
                        Modifier.fillMaxSize().padding(24.dp),
                        verticalArrangement = Arrangement.Center,
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Text(
                            "Pick one photo to tune the look. Nothing leaves your phone.",
                            style = MaterialTheme.typography.bodyLarge,
                        )
                        Button(onClick = ::pick, modifier = Modifier.padding(top = 16.dp)) {
                            Icon(Icons.Filled.AddPhotoAlternate, null)
                            Text("  Pick a photo")
                        }
                    }
                }
            } else {
                Box(Modifier.fillMaxWidth().height(440.dp).padding(vertical = 8.dp)) {
                    CompareImage(before, s.after ?: before, Modifier.fillMaxSize())
                }
                RunControls(s, onStart = vm::start, onStop = vm::stop, onPick = ::pick)
            }
            s.error?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(vertical = 4.dp)) }

            // ---- per-face scores ----
            if (s.faces.isNotEmpty()) {
                Text(
                    "Similarity to the original (ArcFace): below 0.25 not matched, up to 0.40 borderline, above recognisable" +
                        if (s.settings.change == ChangeLevel.STRONG) "" else ". Light and Medium stay above on purpose.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(vertical = 6.dp)) {
                    s.faces.filter { !it.skipped }.forEach { f ->
                        ScoreBadge(
                            "Face ${f.index + 1}: " + scoreLabel(f.similarity, f.blurred, f.redetected) +
                                (if (f.attempts > 1 && !f.blurred) " (x${f.attempts})" else "") + keptLabel(f),
                            scoreColor(f.similarity, f.blurred),
                        )
                    }
                    s.faces.count { it.skipped }.takeIf { it > 0 }?.let { ScoreBadge("$it left as is", scoreColor(null)) }
                }
                if (s.faces.any { it.blurred }) {
                    Text(
                        if (s.faces.any { it.blurReason == BlurReason.GENDER }) {
                            "A blurred face could not be replaced without changing its gender or convincingly enough, so it was blurred instead."
                        } else {
                            "A blurred face could not be replaced convincingly enough, so it was blurred instead of risking a recognisable result."
                        },
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }

            LogPanel(Modifier.padding(vertical = 4.dp), initiallyOpen = s.busy)

            // ---- identity ----
            Section("How much to change") {
                Choice(
                    listOf(ChangeLevel.LIGHT to "Light", ChangeLevel.MEDIUM to "Medium", ChangeLevel.STRONG to "Strong"),
                    s.settings.change,
                    { level ->
                        // Each level starts from the angle that suits it; the slider still fine-tunes.
                        when (level) {
                            ChangeLevel.LIGHT -> vm.pickedLook()
                            ChangeLevel.MEDIUM -> vm.change { it.copy(change = level, difference = 65f, look = null) }
                            ChangeLevel.STRONG -> vm.change { it.copy(change = level, difference = 80f, look = null) }
                        }
                    },
                )
                Text(
                    when (s.settings.change) {
                        ChangeLevel.LIGHT -> "A little different: same age, skin, beard and look, different eyes, brows, nose and mouth. " +
                            "People who know you may still recognise you, and face-recognition software usually still matches."
                        ChangeLevel.MEDIUM -> "Clearly a different person to most people; face-recognition software may still match."
                        ChangeLevel.STRONG -> "Changed until face-recognition software no longer matches the face (below 0.25); " +
                            "a face that cannot get there is blurred."
                    },
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(top = 4.dp),
                )
            }

            Section("New identity") {
                if (s.settings.ownLook) {
                    if (s.settings.look != null) {
                        Text(
                            "Using your chosen face: the same one in every photo, and never blurred.",
                            style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(bottom = 4.dp),
                        )
                    } else {
                        TextButton(onClick = vm::pickedLook) { Text("Back to your chosen face") }
                    }
                }
                SliderRow(
                    "How different", s.settings.difference, 0f..90f, { "${it.roundToInt()}°" },
                    onCommit = { v -> vm.change { it.copy(difference = v.roundToInt().toFloat()) } },
                    help = "Angle between the original and the new identity. 70-90° gives a stranger.",
                )
                var seedText by rememberSaveable(s.settings.seed) { mutableStateOf(s.settings.seed.toString()) }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    OutlinedTextField(
                        value = seedText,
                        onValueChange = { seedText = it.filter(Char::isDigit).take(12) },
                        label = { Text("Seed") },
                        singleLine = true,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Done),
                        keyboardActions = KeyboardActions(onDone = { seedText.toLongOrNull()?.let { v -> vm.change { it.copy(seed = v) } } }),
                        modifier = Modifier.weight(1f),
                    )
                    FilledTonalButton(onClick = vm::anotherFace, modifier = Modifier.padding(start = 8.dp)) {
                        Icon(Icons.Filled.Casino, null)
                        Text(" Try another face")
                    }
                }
                SwitchRow(
                    "Keep age", s.settings.keepAge, { v -> vm.change { it.copy(keepAge = v) } },
                    help = "The new face stays within 6 years of the original's age. Gender, beard and glasses are always kept.",
                )
                Text("Identity", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp, bottom = 4.dp))
                Choice(
                    listOf(IdentityMode.SAME_FAKE to "Same fake person in every photo", IdentityMode.EACH_OWN to "Each person gets their own fake"),
                    s.settings.identityMode, { m -> vm.change { it.copy(identityMode = m) } },
                )
                if (s.locked != null && s.settings.identityMode == IdentityMode.SAME_FAKE) {
                    AssistChip(onClick = vm::unlock, label = { Text("Identity locked from preset - tap to pick a new one") }, leadingIcon = { Icon(Icons.Filled.Lock, null) })
                }
                Text("Faces", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp, bottom = 4.dp))
                Choice(
                    listOf(FaceSelection.MINE to "Only my face", FaceSelection.ALL to "All faces", FaceSelection.LARGEST to "Largest only"),
                    s.settings.faces, { f -> vm.change { it.copy(faces = f) } },
                )
            }

            // ---- realism ----
            ExpandableSection("Realism") {
                Text("Detail restorer", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(bottom = 4.dp))
                val installed = mapOf(
                    RestorerKind.CODEFORMER to models.isInstalled(ModelCatalog.CODEFORMER),
                    RestorerKind.GFPGAN to models.isInstalled(ModelCatalog.GFPGAN),
                    RestorerKind.GPEN to models.isInstalled(ModelCatalog.GPEN),
                    RestorerKind.NONE to true,
                )
                Choice(
                    listOf(RestorerKind.CODEFORMER to "CodeFormer", RestorerKind.GFPGAN to "GFPGAN", RestorerKind.GPEN to "GPEN", RestorerKind.NONE to "None"),
                    realism.restorer, { k -> vm.change { it.copy(realism = it.realism.copy(restorer = k)) } },
                    enabled = { installed[it] == true },
                )
                SliderRow("Restore strength", realism.restoreStrength, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(restoreStrength = v)) } },
                    enabled = realism.restorer != RestorerKind.NONE)
                SliderRow("Fidelity", realism.fidelity, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(fidelity = v)) } },
                    enabled = realism.restorer == RestorerKind.CODEFORMER,
                    help = "CodeFormer only: higher stays closer to the swapped face, lower invents more detail.")
                SliderRow("Skin-tone match", realism.skinToneMatch, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(skinToneMatch = v)) } })
                SliderRow("Mask size", realism.maskSize, -1f..1f, { "%+.0f%%".format(it * 100) },
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(maskSize = v)) } },
                    help = "Larger replaces more of the jaw and forehead: less of the original shape survives.")
                SliderRow("Edge softness", realism.edgeSoftness, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(edgeSoftness = v)) } })
                SliderRow("Skin texture", realism.skinTexture, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(skinTexture = v)) } },
                    help = "Natural pores, relief and lip creases on the new face. They are made up, not copied from the photo. Lower is smoother.")
                SliderRow("Fine detail", realism.fineDetail, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(fineDetail = v)) } },
                    help = "Redraws brow hairs, lashes, nostril edges and lips so they stay sharp.")
                SliderRow("Grain", realism.grain, 0f..1f, ::pct,
                    onCommit = { v -> vm.change { it.copy(realism = it.realism.copy(grain = v)) } },
                    help = "Matches the photo's sensor noise so the new face does not look pasted on.")
            }

            val canSave = !s.busy && (s.canSave || (s.presetId != null && (s.locked != null || s.settings.identityMode == IdentityMode.EACH_OWN)))
            Button(onClick = { askName = true }, enabled = canSave, modifier = Modifier.fillMaxWidth().padding(vertical = 16.dp)) {
                Text(if (s.presetId == null) "Save preset" else "Save changes")
            }
        }
    }

    if (askName) {
        var name by remember { mutableStateOf(s.name.ifEmpty { "My preset" }) }
        AlertDialog(
            onDismissRequest = { askName = false },
            title = { Text("Preset name") },
            text = { OutlinedTextField(value = name, onValueChange = { name = it.take(40) }, singleLine = true) },
            confirmButton = { TextButton(onClick = { askName = false; vm.save(name) }, enabled = name.isNotBlank()) { Text("Save") } },
            dismissButton = { TextButton(onClick = { askName = false }) { Text("Cancel") } },
        )
    }
}

private fun pct(v: Float) = "${(v * 100).roundToInt()}%"

/** What a replaced face kept from the original: gender, beard, glasses. */
private fun keptLabel(f: FaceOutcome): String = kept(f).takeIf { it.isNotEmpty() }?.joinToString(", ", prefix = " · ") ?: ""

/**
 * Start and stop, a progress bar with the current step, and a running clock,
 * so it is always plain whether the preview is working or done.
 */
@Composable
private fun RunControls(s: EditorState, onStart: () -> Unit, onStop: () -> Unit, onPick: () -> Unit) {
    var now by remember { mutableStateOf(android.os.SystemClock.elapsedRealtime()) }
    LaunchedEffect(s.busy) {
        while (s.busy) {
            now = android.os.SystemClock.elapsedRealtime()
            kotlinx.coroutines.delay(500)
        }
    }
    Column(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (s.busy) {
                OutlinedButton(onClick = onStop) { Icon(Icons.Filled.Stop, null); Text("  Stop") }
            } else {
                Button(onClick = onStart) {
                    Icon(Icons.Filled.PlayArrow, null)
                    Text(if (s.after == null) "  Start" else "  Run again")
                }
            }
            TextButton(onClick = onPick, enabled = !s.busy) { Text("Change photo") }
            if (s.renderMs > 0 && !s.busy) Text("took %.1f s".format(s.renderMs / 1000f), style = MaterialTheme.typography.labelMedium)
        }
        if (s.busy) {
            val secs = ((now - s.startedAt).coerceAtLeast(0) / 1000).toInt()
            LinearProgressIndicator(progress = { s.progress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth().padding(top = 4.dp))
            Text(
                "%d%%  ·  %d:%02d  ·  %s".format((s.progress * 100).toInt(), secs / 60, secs % 60, s.stage),
                style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(vertical = 4.dp),
            )
        } else if (s.stale) {
            Text("Settings changed: press Run again to see them.", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.tertiary)
        } else if (s.after == null && s.error == null) {
            Text("Press Start to replace the faces in this photo.", style = MaterialTheme.typography.labelMedium)
        }
    }
}
