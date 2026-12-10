package com.pikasso.core.ml

import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.io.path.createTempFile
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** Reads initializers from a hand-encoded ONNX protobuf, including fields it must skip. */
class OnnxInitializersTest {

    private class Proto {
        val out = ByteArrayOutputStream()
        fun varint(v: Long): Proto {
            var x = v
            while (x and 0x7FL.inv() != 0L) { out.write(((x and 0x7F) or 0x80).toInt()); x = x ushr 7 }
            out.write(x.toInt())
            return this
        }
        fun key(field: Int, wt: Int) = varint(((field shl 3) or wt).toLong())
        fun int(field: Int, v: Long) = key(field, 0).varint(v)
        fun bytes(field: Int, b: ByteArray) = key(field, 2).varint(b.size.toLong()).also { out.write(b) }
        fun string(field: Int, s: String) = bytes(field, s.toByteArray())
        fun fixed32(field: Int, f: Float) = key(field, 5).also {
            out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(f).array())
        }
        fun toByteArray(): ByteArray = out.toByteArray()
    }

    private fun le(values: FloatArray): ByteArray {
        val bb = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach { bb.putFloat(it) }
        return bb.array()
    }

    private fun model(vararg initializers: ByteArray): File {
        val graph = Proto()
            .bytes(1, Proto().string(1, "x").string(2, "y").string(4, "Gemm").toByteArray()) // a node to skip
            .string(2, "graph-name")
        initializers.forEach { graph.bytes(5, it) }
        graph.bytes(11, Proto().string(1, "input").toByteArray()) // graph input, skipped
        val m = Proto().int(1, 8).string(2, "test-producer").bytes(7, graph.toByteArray()).int(5, 1)
        return createTempFile("init", ".onnx").toFile().apply { writeBytes(m.toByteArray()); deleteOnExit() }
    }

    @Test
    fun readsLastInitializerFromRawData() {
        val packed = Proto().bytes(1, Proto().varint(2).varint(3).toByteArray()).int(2, 1)
            .bytes(4, le(FloatArray(6) { it.toFloat() })).string(8, "first").toByteArray()
        val values = floatArrayOf(0.5f, -1.25f, 3e-7f, 1e9f)
        val raw = Proto().int(1, 2).int(1, 2).int(2, 1).string(8, "initializer").bytes(9, le(values)).toByteArray()
        val file = model(packed, raw)
        val t = OnnxInitializers.readLast(file)
        assertEquals("initializer", t.name)
        assertContentEquals(longArrayOf(2, 2), t.dims)
        assertContentEquals(values, t.floats)
        val all = OnnxInitializers.list(file)
        assertEquals(listOf("first", "initializer"), all.map { it.first })
        assertContentEquals(longArrayOf(2, 3), all[0].second)
    }

    @Test
    fun readsUnpackedFloatData() {
        val t = Proto().int(1, 3).int(2, 1).fixed32(4, 1f).fixed32(4, 2f).fixed32(4, 3f).string(8, "w").toByteArray()
        assertContentEquals(floatArrayOf(1f, 2f, 3f), OnnxInitializers.readLast(model(t)).floats)
    }

    @Test
    fun rejectsWrongTypeOrSize() {
        val int64 = Proto().int(1, 1).int(2, 7).string(8, "ids").bytes(9, ByteArray(8)).toByteArray()
        assertFailsWith<IllegalArgumentException> { OnnxInitializers.readLast(model(int64)) }
        val short = Proto().int(1, 4).int(2, 1).string(8, "w").bytes(9, le(floatArrayOf(1f))).toByteArray()
        assertFailsWith<IllegalArgumentException> { OnnxInitializers.readLast(model(short)) }
    }
}
