package com.pikasso.app.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Before/after comparison: the original on the left of the divider, the
 * result on the right. Pinch or double-tap to zoom (up to past 100 %, so seams
 * can be checked pixel by pixel) and drag to pan; the slider moves the divider.
 */
@Composable
fun CompareImage(before: ImageBitmap, after: ImageBitmap, modifier: Modifier = Modifier) {
    var split by remember { mutableFloatStateOf(0.5f) }
    var scale by remember(before) { mutableFloatStateOf(1f) }
    var offset by remember(before) { mutableStateOf(Offset.Zero) }
    var canvasSize by remember { mutableStateOf(Size.Zero) }

    fun fit(size: Size): Pair<Offset, Size> {
        val s = min(size.width / before.width, size.height / before.height)
        val w = before.width * s
        val h = before.height * s
        return Offset((size.width - w) / 2, (size.height - h) / 2) to Size(w, h)
    }

    fun maxScale(size: Size): Float {
        val (_, fitted) = fit(size)
        // Allow at least 2x past one image pixel per screen pixel.
        return max(4f, 2f * before.width / max(1f, fitted.width))
    }

    fun clampOffset(o: Offset, s: Float, size: Size): Offset {
        val (_, fitted) = fit(size)
        val maxX = max(0f, (fitted.width * s - size.width) / 2) + 0f
        val maxY = max(0f, (fitted.height * s - size.height) / 2) + 0f
        val extraX = (fitted.width * s - fitted.width) / 2
        val extraY = (fitted.height * s - fitted.height) / 2
        return Offset(o.x.coerceIn(-max(maxX, extraX), max(maxX, extraX)), o.y.coerceIn(-max(maxY, extraY), max(maxY, extraY)))
    }

    Column(modifier) {
        Canvas(
            Modifier
                .fillMaxWidth()
                .weight(1f)
                .pointerInput(before) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        val size = Size(this.size.width.toFloat(), this.size.height.toFloat())
                        scale = (scale * zoom).coerceIn(1f, maxScale(size))
                        offset = clampOffset(offset + pan, scale, size)
                    }
                }
                .pointerInput(before) {
                    detectTapGestures(onDoubleTap = { tap ->
                        val size = Size(this.size.width.toFloat(), this.size.height.toFloat())
                        if (scale > 1.01f) {
                            scale = 1f; offset = Offset.Zero
                        } else {
                            val target = min(maxScale(size), 3f)
                            val centre = Offset(size.width / 2, size.height / 2)
                            scale = target
                            offset = clampOffset((centre - tap) * (target - 1f), target, size)
                        }
                    })
                },
        ) {
            canvasSize = size
            val (origin, fitted) = fit(size)
            val w = fitted.width * scale
            val h = fitted.height * scale
            val centre = Offset(size.width / 2, size.height / 2) + offset
            val topLeft = Offset(centre.x - w / 2 + (origin.x - (size.width - fitted.width) / 2), centre.y - h / 2)
            val dstOffset = IntOffset(topLeft.x.roundToInt(), topLeft.y.roundToInt())
            val dstSize = IntSize(w.roundToInt().coerceAtLeast(1), h.roundToInt().coerceAtLeast(1))
            val quality = if (w / before.width >= 1.5f) FilterQuality.None else FilterQuality.High
            val splitX = size.width * split
            clipRect(right = splitX) { draw(before, dstOffset, dstSize, quality) }
            clipRect(left = splitX) { draw(after, dstOffset, dstSize, quality) }
            drawLine(Color.White, Offset(splitX, 0f), Offset(splitX, size.height), strokeWidth = 2.dp.toPx())
        }
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Before", style = MaterialTheme.typography.labelMedium)
            Slider(value = split, onValueChange = { split = it }, modifier = Modifier.weight(1f).padding(horizontal = 8.dp))
            Text("After", style = MaterialTheme.typography.labelMedium)
        }
    }
}

private fun DrawScope.draw(img: ImageBitmap, dst: IntOffset, size: IntSize, quality: FilterQuality) {
    drawImage(img, srcOffset = IntOffset.Zero, srcSize = IntSize(img.width, img.height), dstOffset = dst, dstSize = size, filterQuality = quality)
}
