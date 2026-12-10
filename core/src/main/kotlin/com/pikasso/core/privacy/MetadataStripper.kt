package com.pikasso.core.privacy

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Removes every piece of metadata from an encoded image while leaving the
 * pixels untouched: EXIF (GPS, camera, timestamps, thumbnails), XMP, IPTC,
 * comments, maker notes, and anything appended after the image data, such as
 * Samsung's trailer or the gain-map and depth images some phones attach (which
 * can contain a copy of the original, un-anonymised scene).
 *
 * Kept: what is needed to decode and show colours correctly - JFIF, Adobe
 * colour-transform and ICC profile segments in JPEG; palette, transparency and
 * colour-space chunks in PNG; the bitstream, alpha, animation and ICC chunks in
 * WebP.
 */
object MetadataStripper {

    enum class Format { JPEG, PNG, WEBP }

    fun detect(bytes: ByteArray): Format? = when {
        bytes.size > 3 && bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte() -> Format.JPEG
        bytes.size > 8 && bytes.copyOfRange(0, 8).contentEquals(PNG_SIGNATURE) -> Format.PNG
        bytes.size > 12 && String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF" &&
            String(bytes, 8, 4, Charsets.US_ASCII) == "WEBP" -> Format.WEBP
        else -> null
    }

    fun strip(bytes: ByteArray): ByteArray = when (detect(bytes)) {
        Format.JPEG -> stripJpeg(bytes)
        Format.PNG -> stripPng(bytes)
        Format.WEBP -> stripWebp(bytes)
        null -> throw IllegalArgumentException("not a JPEG, PNG or WebP image")
    }

    // ---- JPEG -------------------------------------------------------------------

    fun stripJpeg(src: ByteArray): ByteArray {
        val out = ByteArrayOutputStream(src.size)
        require(src.size >= 4 && u8(src, 0) == 0xFF && u8(src, 1) == 0xD8) { "not a JPEG" }
        out.write(0xFF); out.write(0xD8)
        var i = 2
        while (i < src.size) {
            // Find the next marker (skip fill bytes).
            if (u8(src, i) != 0xFF) throw IllegalArgumentException("corrupt JPEG: expected marker at $i")
            while (i < src.size && u8(src, i) == 0xFF) i++
            if (i >= src.size) break
            val marker = u8(src, i)
            i++
            when {
                marker == 0xD9 -> { // EOI: stop, dropping anything appended after the image
                    out.write(0xFF); out.write(0xD9)
                    return out.toByteArray()
                }
                marker == 0x01 || marker in 0xD0..0xD7 -> { // standalone markers
                    out.write(0xFF); out.write(marker)
                }
                else -> {
                    require(i + 2 <= src.size) { "corrupt JPEG: truncated segment" }
                    val len = (u8(src, i) shl 8) or u8(src, i + 1)
                    require(len >= 2 && i + len <= src.size) { "corrupt JPEG: bad segment length" }
                    val keep = keepJpegSegment(marker, src, i + 2, len - 2)
                    if (keep) {
                        out.write(0xFF); out.write(marker)
                        out.write(src, i, len)
                    }
                    i += len
                    if (marker == 0xDA) {
                        // Entropy-coded scan data runs until the next marker that is not
                        // byte stuffing (FF00) or a restart marker (FFD0-FFD7).
                        val start = i
                        while (i < src.size) {
                            if (u8(src, i) == 0xFF && i + 1 < src.size) {
                                val n = u8(src, i + 1)
                                if (n != 0x00 && n !in 0xD0..0xD7) break
                            }
                            i++
                        }
                        out.write(src, start, i - start)
                    }
                }
            }
        }
        // No EOI found: close the stream properly.
        out.write(0xFF); out.write(0xD9)
        return out.toByteArray()
    }

    private fun keepJpegSegment(marker: Int, src: ByteArray, payload: Int, length: Int): Boolean {
        if (marker == 0xFE) return false // COM
        if (marker !in 0xE0..0xEF) return true // frame, tables, scans
        val id = String(src, payload, minOf(length, 14), Charsets.ISO_8859_1)
        return when (marker) {
            0xE0 -> id.startsWith("JFIF\u0000") // APP0 JFIF only (not JFXX thumbnails)
            0xE2 -> id.startsWith("ICC_PROFILE\u0000") // colour profile
            0xEE -> id.startsWith("Adobe") // colour transform flag, needed to decode CMYK/YCCK
            else -> false // APP1 EXIF/XMP, APP13 IPTC, maker notes, MPF, ...
        }
    }

    // ---- PNG --------------------------------------------------------------------

    private val PNG_SIGNATURE = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)
    private val PNG_KEEP = setOf("IHDR", "PLTE", "IDAT", "IEND", "tRNS", "gAMA", "cHRM", "sRGB", "iCCP", "sBIT", "cICP", "mDCv", "cLLi")

    fun stripPng(src: ByteArray): ByteArray {
        require(detect(src) == Format.PNG) { "not a PNG" }
        val out = ByteArrayOutputStream(src.size)
        out.write(PNG_SIGNATURE)
        var i = 8
        while (i + 8 <= src.size) {
            val len = ByteBuffer.wrap(src, i, 4).int
            require(len >= 0 && i + 12 + len <= src.size) { "corrupt PNG chunk at $i" }
            val type = String(src, i + 4, 4, Charsets.US_ASCII)
            if (type in PNG_KEEP) out.write(src, i, 12 + len)
            i += 12 + len
            if (type == "IEND") break
        }
        return out.toByteArray()
    }

    // ---- WebP -------------------------------------------------------------------

    private val WEBP_KEEP = setOf("VP8 ", "VP8L", "VP8X", "ALPH", "ANIM", "ANMF", "ICCP")

    fun stripWebp(src: ByteArray): ByteArray {
        require(detect(src) == Format.WEBP) { "not a WebP" }
        val body = ByteArrayOutputStream(src.size)
        var i = 12
        val riffEnd = minOf(src.size, 8 + ByteBuffer.wrap(src, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int)
        while (i + 8 <= riffEnd) {
            val fourcc = String(src, i, 4, Charsets.US_ASCII)
            val len = ByteBuffer.wrap(src, i + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            val padded = len + (len and 1)
            require(len >= 0 && i + 8 + len <= src.size) { "corrupt WebP chunk at $i" }
            if (fourcc in WEBP_KEEP) {
                val chunk = src.copyOfRange(i, minOf(src.size, i + 8 + padded))
                if (fourcc == "VP8X") {
                    // Clear the EXIF (0x08) and XMP (0x04) flags now those chunks are gone.
                    chunk[8] = (chunk[8].toInt() and 0x08.inv() and 0x04.inv()).toByte()
                }
                body.write(chunk)
            }
            i += 8 + padded
        }
        val payload = body.toByteArray()
        val out = ByteBuffer.allocate(12 + payload.size).order(ByteOrder.LITTLE_ENDIAN)
        out.put("RIFF".toByteArray(Charsets.US_ASCII))
        out.putInt(4 + payload.size)
        out.put("WEBP".toByteArray(Charsets.US_ASCII))
        out.put(payload)
        return out.array()
    }

    /** True if [bytes] still contains any marker of metadata this class removes. For tests and a final check. */
    fun containsMetadata(bytes: ByteArray): Boolean = when (detect(bytes)) {
        Format.JPEG -> jpegSegments(bytes).any { (m, id) -> m == 0xFE || (m in 0xE0..0xEF && !(m == 0xE0 && id.startsWith("JFIF")) && !(m == 0xE2 && id.startsWith("ICC_PROFILE")) && !(m == 0xEE && id.startsWith("Adobe"))) } ||
            trailingAfterEoi(bytes)
        Format.PNG -> pngChunks(bytes).any { it !in PNG_KEEP }
        Format.WEBP -> webpChunks(bytes).any { it !in WEBP_KEEP }
        null -> false
    }

    internal fun jpegSegments(src: ByteArray): List<Pair<Int, String>> {
        val out = ArrayList<Pair<Int, String>>()
        var i = 2
        while (i + 4 <= src.size) {
            if (u8(src, i) != 0xFF) break
            while (i < src.size && u8(src, i) == 0xFF) i++
            val marker = u8(src, i)
            i++
            if (marker == 0xD9 || marker == 0xDA) break
            if (marker == 0x01 || marker in 0xD0..0xD7) continue
            val len = (u8(src, i) shl 8) or u8(src, i + 1)
            out += marker to String(src, i + 2, minOf(maxOf(len - 2, 0), 14), Charsets.ISO_8859_1)
            i += len
        }
        return out
    }

    private fun trailingAfterEoi(src: ByteArray): Boolean {
        // The last two bytes of a stripped file are the EOI marker.
        return !(src.size >= 2 && u8(src, src.size - 2) == 0xFF && u8(src, src.size - 1) == 0xD9)
    }

    internal fun pngChunks(src: ByteArray): List<String> {
        val out = ArrayList<String>()
        var i = 8
        while (i + 8 <= src.size) {
            val len = ByteBuffer.wrap(src, i, 4).int
            out += String(src, i + 4, 4, Charsets.US_ASCII)
            i += 12 + len
        }
        return out
    }

    internal fun webpChunks(src: ByteArray): List<String> {
        val out = ArrayList<String>()
        var i = 12
        while (i + 8 <= src.size) {
            out += String(src, i, 4, Charsets.US_ASCII)
            val len = ByteBuffer.wrap(src, i + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            i += 8 + len + (len and 1)
        }
        return out
    }

    private fun u8(b: ByteArray, i: Int) = b[i].toInt() and 0xFF
}
