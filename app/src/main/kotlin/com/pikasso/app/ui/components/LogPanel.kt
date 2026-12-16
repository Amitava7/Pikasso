package com.pikasso.app.ui.components

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pikasso.app.graph
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * The live diagnostic log, newest at the bottom, with ways to get it off the
 * phone: save it as a text file anywhere, share it to any app, or copy it.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun LogPanel(modifier: Modifier = Modifier, initiallyOpen: Boolean = false, height: Int = 260) {
    val context = LocalContext.current
    val log = context.graph.log
    val lines by log.lines.collectAsState()
    var open by remember { mutableStateOf(initiallyOpen) }
    val saver = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/plain")) { uri ->
        if (uri != null) {
            val ok = runCatching {
                context.contentResolver.openOutputStream(uri, "wt")!!.use { it.write(log.text().toByteArray()) }
            }.isSuccess
            Toast.makeText(context, if (ok) "Log saved" else "Could not save the log", Toast.LENGTH_SHORT).show()
        }
    }

    Column(modifier.fillMaxWidth()) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            TextButton(onClick = { open = !open }) { Text(if (open) "Hide log" else "Show log (${lines.size} lines)") }
            AssistChip(
                onClick = { saver.launch("pikasso-log-" + SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date()) + ".txt") },
                label = { Text("Save log") }, leadingIcon = { Icon(Icons.Filled.Save, null) },
            )
            AssistChip(
                onClick = {
                    val send = Intent(Intent.ACTION_SEND).setType("text/plain")
                        .putExtra(Intent.EXTRA_SUBJECT, "Pikasso log")
                        .putExtra(Intent.EXTRA_TEXT, log.text().takeLast(SHARE_CHARS))
                    context.startActivity(Intent.createChooser(send, "Share the log"))
                },
                label = { Text("Share") }, leadingIcon = { Icon(Icons.Filled.Share, null) },
            )
            AssistChip(
                onClick = {
                    val cm = context.getSystemService(ClipboardManager::class.java)
                    cm.setPrimaryClip(ClipData.newPlainText("Pikasso log", log.text().takeLast(SHARE_CHARS)))
                    Toast.makeText(context, "Log copied", Toast.LENGTH_SHORT).show()
                },
                label = { Text("Copy") }, leadingIcon = { Icon(Icons.Filled.ContentCopy, null) },
            )
        }
        if (open) {
            val list = rememberLazyListState()
            LaunchedEffect(lines.size) { if (lines.isNotEmpty()) list.scrollToItem(lines.size - 1) }
            LazyColumn(
                state = list,
                modifier = Modifier.fillMaxWidth().height(height.dp).clip(RoundedCornerShape(8.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant).padding(6.dp),
            ) {
                items(lines) { line ->
                    Text(line, fontFamily = FontFamily.Monospace, fontSize = 10.sp, lineHeight = 12.sp)
                }
            }
        }
    }
}

/** Share and copy stay well under Android's limits for one intent. */
private const val SHARE_CHARS = 200_000
