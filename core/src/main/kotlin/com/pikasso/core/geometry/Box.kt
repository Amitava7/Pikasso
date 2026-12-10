package com.pikasso.core.geometry

import kotlin.math.max
import kotlin.math.min

/** Axis-aligned box in image pixels. */
data class Box(val x1: Float, val y1: Float, val x2: Float, val y2: Float) {
    val width get() = x2 - x1
    val height get() = y2 - y1
    val cx get() = (x1 + x2) / 2f
    val cy get() = (y1 + y2) / 2f
    val area get() = max(0f, width) * max(0f, height)
    val size get() = max(width, height)

    fun iou(o: Box): Float {
        val ix = max(0f, min(x2, o.x2) - max(x1, o.x1))
        val iy = max(0f, min(y2, o.y2) - max(y1, o.y1))
        val inter = ix * iy
        val union = area + o.area - inter
        return if (union <= 0f) 0f else inter / union
    }

    /** Fraction of this box covered by [o]. */
    fun coveredBy(o: Box): Float {
        val ix = max(0f, min(x2, o.x2) - max(x1, o.x1))
        val iy = max(0f, min(y2, o.y2) - max(y1, o.y1))
        return if (area <= 0f) 0f else ix * iy / area
    }

    fun scaled(factor: Float): Box {
        val hw = width * factor / 2f
        val hh = height * factor / 2f
        return Box(cx - hw, cy - hh, cx + hw, cy + hh)
    }

    fun square(): Box {
        val s = size / 2f
        return Box(cx - s, cy - s, cx + s, cy + s)
    }

    fun contains(x: Float, y: Float) = x in x1..x2 && y in y1..y2

    companion object {
        fun around(points: FloatArray): Box {
            var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE
            var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
            var i = 0
            while (i < points.size) {
                minX = min(minX, points[i]); maxX = max(maxX, points[i])
                minY = min(minY, points[i + 1]); maxY = max(maxY, points[i + 1])
                i += 2
            }
            return Box(minX, minY, maxX, maxY)
        }
    }
}

/** Greedy non-maximum suppression; returns kept indices in descending score order. */
fun nms(boxes: List<Box>, scores: FloatArray, iouThreshold: Float): List<Int> {
    val order = scores.indices.sortedByDescending { scores[it] }
    val keep = ArrayList<Int>()
    val suppressed = BooleanArray(boxes.size)
    for (i in order) {
        if (suppressed[i]) continue
        keep += i
        for (j in order) {
            if (!suppressed[j] && j != i && boxes[i].iou(boxes[j]) > iouThreshold) suppressed[j] = true
        }
    }
    return keep
}
