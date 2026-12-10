package com.pikasso.core.ml

import java.io.Closeable
import java.io.EOFException
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Reads initializers (weights) out of an .onnx file without loading it: a
 * streaming protobuf walk that seeks over every tensor it does not want.
 *
 * InSwapper keeps the matrix that maps an ArcFace embedding into its latent
 * space ("emap") as the graph's last initializer, unused by any node, so ONNX
 * Runtime drops it on load. InsightFace reads it with onnx.load(); on a phone
 * that would mean parsing 555 MB, so this reads just that one 1 MB tensor.
 */
object OnnxInitializers {

    class Tensor(val name: String, val dims: LongArray, val dataType: Int, val floats: FloatArray)

    /** The last initializer in the graph, InsightFace's `graph.initializer[-1]`. */
    fun readLast(file: File): Tensor = ProtoReader(file).use { r ->
        val graph = r.findField(0, r.size, GRAPH_FIELD) ?: error("${file.name}: no graph")
        var last: LongRange? = null
        r.forEachField(graph.first, graph.last + 1) { field, wireType, start, length ->
            if (field == INITIALIZER_FIELD && wireType == 2) last = start until start + length
        }
        val range = last ?: error("${file.name}: graph has no initializers")
        r.parseTensor(range.first, range.last + 1)
    }

    /** Every initializer's name and shape, for diagnostics and tests. */
    fun list(file: File): List<Pair<String, LongArray>> = ProtoReader(file).use { r ->
        val graph = r.findField(0, r.size, GRAPH_FIELD) ?: error("${file.name}: no graph")
        val out = ArrayList<Pair<String, LongArray>>()
        r.forEachField(graph.first, graph.last + 1) { field, wireType, start, length ->
            if (field == INITIALIZER_FIELD && wireType == 2) {
                val t = r.parseTensorHeader(start, start + length)
                out += t.first to t.second
            }
        }
        out
    }

    private const val GRAPH_FIELD = 7 // ModelProto.graph
    private const val INITIALIZER_FIELD = 5 // GraphProto.initializer

    private const val FLOAT = 1

    private class ProtoReader(file: File) : Closeable {
        private val raf = RandomAccessFile(file, "r")
        private val channel = raf.channel
        val size: Long = raf.length()
        private val buf = ByteBuffer.allocate(1 shl 16)
        private var bufStart = 0L
        private var bufLen = 0
        var pos = 0L

        private fun byte(): Int {
            if (pos < bufStart || pos >= bufStart + bufLen) fill(pos)
            return buf.get((pos++ - bufStart).toInt()).toInt() and 0xFF
        }

        private fun fill(p: Long) {
            buf.clear()
            channel.position(p)
            bufLen = channel.read(buf)
            bufStart = p
            if (bufLen <= 0) throw EOFException("unexpected end of model file at $p")
        }

        fun varint(): Long {
            var shift = 0
            var result = 0L
            while (true) {
                val b = byte()
                result = result or ((b and 0x7F).toLong() shl shift)
                if (b and 0x80 == 0) return result
                shift += 7
                if (shift > 63) error("malformed varint at $pos")
            }
        }

        fun bytes(n: Int): ByteArray {
            val out = ByteArray(n)
            var off = 0
            while (off < n) {
                if (pos < bufStart || pos >= bufStart + bufLen) fill(pos)
                val avail = (bufStart + bufLen - pos).toInt()
                val take = minOf(avail, n - off)
                val start = (pos - bufStart).toInt()
                for (i in 0 until take) out[off + i] = buf.get(start + i)
                off += take
                pos += take
            }
            return out
        }

        /** Calls [body] for every field in [start, end) with (field, wireType, payloadStart, payloadLength). */
        fun forEachField(start: Long, end: Long, body: (Int, Int, Long, Long) -> Unit) {
            pos = start
            while (pos < end) {
                val key = varint()
                val field = (key ushr 3).toInt()
                val wt = (key and 7).toInt()
                when (wt) {
                    0 -> { val s = pos; varint(); body(field, wt, s, pos - s) }
                    1 -> { body(field, wt, pos, 8); pos += 8 }
                    2 -> {
                        val len = varint()
                        val s = pos
                        body(field, wt, s, len)
                        pos = s + len
                    }
                    5 -> { body(field, wt, pos, 4); pos += 4 }
                    else -> error("unsupported wire type $wt at $pos")
                }
            }
        }

        fun findField(start: Long, end: Long, wanted: Int): LongRange? {
            var found: LongRange? = null
            pos = start
            while (pos < end && found == null) {
                val key = varint()
                val field = (key ushr 3).toInt()
                val wt = (key and 7).toInt()
                when (wt) {
                    0 -> varint()
                    1 -> pos += 8
                    2 -> {
                        val len = varint()
                        if (field == wanted) found = pos until pos + len
                        pos += len
                    }
                    5 -> pos += 4
                    else -> error("unsupported wire type $wt at $pos")
                }
            }
            return found
        }

        fun parseTensorHeader(start: Long, end: Long): Pair<String, LongArray> {
            var name = ""
            val dims = ArrayList<Long>()
            pos = start
            while (pos < end) {
                val key = varint()
                val field = (key ushr 3).toInt()
                val wt = (key and 7).toInt()
                when {
                    field == 1 && wt == 0 -> dims += varint()
                    field == 1 && wt == 2 -> {
                        val e = varint() + pos
                        while (pos < e) dims += varint()
                    }
                    field == 8 && wt == 2 -> name = String(bytes(varint().toInt()), Charsets.UTF_8)
                    else -> skip(wt)
                }
            }
            return name to dims.toLongArray()
        }

        fun parseTensor(start: Long, end: Long): Tensor {
            var name = ""
            var dataType = 0
            val dims = ArrayList<Long>()
            var raw: ByteArray? = null
            val floats = ArrayList<Float>()
            pos = start
            while (pos < end) {
                val key = varint()
                val field = (key ushr 3).toInt()
                val wt = (key and 7).toInt()
                when {
                    field == 1 && wt == 0 -> dims += varint()
                    field == 1 && wt == 2 -> {
                        val e = varint() + pos
                        while (pos < e) dims += varint()
                    }
                    field == 2 && wt == 0 -> dataType = varint().toInt()
                    field == 4 && wt == 2 -> {
                        val n = varint().toInt()
                        val bb = ByteBuffer.wrap(bytes(n)).order(ByteOrder.LITTLE_ENDIAN)
                        while (bb.remaining() >= 4) floats += bb.float
                    }
                    field == 4 && wt == 5 -> floats += ByteBuffer.wrap(bytes(4)).order(ByteOrder.LITTLE_ENDIAN).float
                    field == 8 && wt == 2 -> name = String(bytes(varint().toInt()), Charsets.UTF_8)
                    field == 9 && wt == 2 -> raw = bytes(varint().toInt())
                    else -> skip(wt)
                }
            }
            require(dataType == FLOAT) { "initializer '$name' has data type $dataType, expected float" }
            val data = raw?.let {
                val bb = ByteBuffer.wrap(it).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                FloatArray(bb.remaining()).also { a -> bb.get(a) }
            } ?: floats.toFloatArray()
            val expected = dims.fold(1L) { a, b -> a * b }
            require(data.size.toLong() == expected) { "initializer '$name' holds ${data.size} values, dims say $expected" }
            return Tensor(name, dims.toLongArray(), dataType, data)
        }

        private fun skip(wt: Int) {
            when (wt) {
                0 -> varint()
                1 -> pos += 8
                2 -> { val len = varint(); pos += len }
                5 -> pos += 4
                else -> error("unsupported wire type $wt at $pos")
            }
        }

        override fun close() = raf.close()
    }
}
