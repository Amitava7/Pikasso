package com.pikasso.app.ui.anonymize

import android.content.Intent
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.pikasso.app.engine.PhotoIO
import com.pikasso.app.graph
import com.pikasso.app.ui.components.CompareImage
import com.pikasso.app.ui.components.ScoreBadge
import com.pikasso.app.ui.components.scoreColor
import com.pikasso.app.ui.components.scoreLabel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.abs
import kotlin.math.roundToInt

/** Full-screen before/after of one result, zoomable to check edges at 100 %. */
@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun ResultViewer(batchId: String, n: Int, onBack: () -> Unit) {
    val context = LocalContext.current
    val batches by context.graph.batches.batches.collectAsState()
    val item = batches.firstOrNull { it.id == batchId }?.items?.firstOrNull { it.n == n }
    val images by produceState<Pair<ImageBitmap, ImageBitmap>?>(null, item?.output) {
        val it = item ?: return@produceState
        val out = it.output ?: return@produceState
        value = withContext(Dispatchers.IO) {
            runCatching {
                // Up to 24 MP each: enough to inspect any face at full size on screen.
                val before = PhotoIO.decode(File(it.input), VIEW_PIXELS)
                val after = PhotoIO.decode(context, Uri.parse(out), VIEW_PIXELS)
                before.asImageBitmap() to after.asImageBitmap()
            }.getOrNull()
        }
    }
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(item?.name ?: "Result") },
                navigationIcon = { IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                actions = {
                    item?.output?.let { out ->
                        IconButton(onClick = {
                            val send = Intent(Intent.ACTION_SEND).setType("image/*")
                                .putExtra(Intent.EXTRA_STREAM, Uri.parse(out)).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            context.startActivity(Intent.createChooser(send, "Share"))
                        }) { Icon(Icons.Filled.Share, "Share") }
                    }
                },
            )
        },
    ) { pad ->
        Column(Modifier.padding(pad).fillMaxSize()) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                val pair = images
                if (pair == null) CircularProgressIndicator() else CompareImage(pair.first, pair.second, Modifier.fillMaxSize())
            }
            if (item != null) {
                FlowRow(
                    Modifier.padding(12.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    item.faces.filter { !it.skipped }.forEachIndexed { i, f ->
                        val path = when {
                            f.blurred -> ""
                            abs(f.yaw) > 60 -> " · profile"
                            else -> ""
                        }
                        val kept = if (f.kept.isEmpty()) "" else " · " + f.kept.joinToString(", ")
                        ScoreBadge("Face ${i + 1}: ${scoreLabel(f.similarity, f.blurred)}$path$kept", scoreColor(f.similarity, f.blurred))
                    }
                    if (item.faces.isEmpty()) Text("No faces were found in this photo.", style = MaterialTheme.typography.bodyMedium)
                }
                Text(
                    "Processed in %.1f s".format(item.millis / 1000f),
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(start = 12.dp, bottom = 12.dp),
                )
            }
        }
    }
}

private const val VIEW_PIXELS = 24_000_000L

@Suppress("unused")
private fun source(file: File) = ImageDecoder.createSource(file)
