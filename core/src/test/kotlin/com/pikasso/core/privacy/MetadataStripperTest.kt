package com.pikasso.core.privacy

import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.CRC32
import javax.imageio.IIOImage
import javax.imageio.ImageIO
import javax.imageio.ImageWriteParam
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class MetadataStripperTest {

    private fun testImage(w: Int = 64, h: Int = 48): BufferedImage {
        val img = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
        for (y in 0 until h) for (x in 0 until w) img.setRGB(x, y, ((x * 4) shl 16) or ((y * 5) shl 8) or ((x * y) and 0xFF))
        return img
    }

    private fun jpeg(img: BufferedImage, progressive: Boolean = false): ByteArray {
        val writer = ImageIO.getImageWritersByFormatName("jpeg").next()
        val out = ByteArrayOutputStream()
        ImageIO.createImageOutputStream(out).use { ios ->
            writer.output = ios
            val p = writer.defaultWriteParam
            if (progressive) p.progressiveMode = ImageWriteParam.MODE_DEFAULT
            writer.write(null, IIOImage(img, null, null), p)
        }
        writer.dispose()
        return out.toByteArray()
    }

    private fun segment(marker: Int, payload: ByteArray): ByteArray {
        val len = payload.size + 2
        return byteArrayOf(0xFF.toByte(), marker.toByte(), (len shr 8).toByte(), len.toByte()) + payload
    }

    private fun ascii(s: String) = s.toByteArray(Charsets.ISO_8859_1)

    /** A JPEG carrying everything a phone camera might add. */
    private fun dirtyJpeg(clean: ByteArray): ByteArray {
        val exif = ascii("Exif\u0000\u0000MM\u0000*\u0000\u0000\u0000\u0008") + ascii("GPSLatitude 51.5007 N GPSLongitude 0.1246 W Make=SAMSUNG Model=SM-S928B DateTimeOriginal=2026:07:14 10:22:31")
        val xmp = ascii("http://ns.adobe.com/xap/1.0/\u0000<x:xmpmeta><exif:GPSLatitude>51,30.04N</exif:GPSLatitude></x:xmpmeta>")
        val iptc = ascii("Photoshop 3.0\u00008BIM\u0004\u0004 City=London")
        val mpf = ascii("MPF\u0000") + ByteArray(40) { it.toByte() }
        val jfxx = ascii("JFXX\u0000\u0010thumbnail-of-original-face")
        val icc = ascii("ICC_PROFILE\u0000\u0001\u0001") + ByteArray(32) { 7 }
        val head = clean.copyOfRange(0, 2)
        val rest = clean.copyOfRange(2, clean.size)
        val trailer = ascii("SEFHsamsung-trailer-depth-map") + jpeg(testImage(16, 16)) // gain map / second image
        return head + segment(0xE1, exif) + segment(0xE1, xmp) + segment(0xED, iptc) + segment(0xE2, mpf) +
            segment(0xE0, jfxx) + segment(0xE2, icc) + segment(0xFE, ascii("secret comment")) + rest + trailer
    }

    private fun pixels(bytes: ByteArray): IntArray {
        val img = ImageIO.read(ByteArrayInputStream(bytes))!!
        return img.getRGB(0, 0, img.width, img.height, null, 0, img.width)
    }

    private fun containsText(bytes: ByteArray, s: String) = String(bytes, Charsets.ISO_8859_1).contains(s)

    @Test
    fun jpegLosesAllMetadataButKeepsPixels() {
        for (progressive in listOf(false, true)) {
            val clean = jpeg(testImage(), progressive)
            val dirty = dirtyJpeg(clean)
            assertTrue(MetadataStripper.containsMetadata(dirty))
            val stripped = MetadataStripper.strip(dirty)
            assertFalse(MetadataStripper.containsMetadata(stripped), "progressive=$progressive")
            for (s in listOf("Exif", "GPS", "SAMSUNG", "SM-S928B", "2026:07:14", "xmpmeta", "Photoshop", "MPF", "JFXX", "secret", "SEFH")) {
                assertFalse(containsText(stripped, s), "'$s' survived (progressive=$progressive)")
            }
            // Colour profile kept, appended images gone, pixels bit-identical.
            val markers = MetadataStripper.jpegSegments(stripped).map { it.first }
            assertTrue(0xE2 in markers, "ICC profile should be kept")
            assertEquals(0xFF, stripped[stripped.size - 2].toInt() and 0xFF)
            assertEquals(0xD9, stripped[stripped.size - 1].toInt() and 0xFF)
            assertContentEquals(pixels(clean), pixels(stripped))
        }
    }

    @Test
    fun cleanJpegIsUnchangedApartFromTrailer() {
        val clean = jpeg(testImage())
        assertContentEquals(clean, MetadataStripper.strip(clean))
    }

    @Test
    fun truncatedJpegGetsClosed() {
        val clean = jpeg(testImage())
        val cut = clean.copyOfRange(0, clean.size - 2) // no EOI
        val stripped = MetadataStripper.strip(cut)
        assertEquals(0xD9, stripped.last().toInt() and 0xFF)
    }

    private fun png(img: BufferedImage): ByteArray = ByteArrayOutputStream().also { ImageIO.write(img, "png", it) }.toByteArray()

    private fun pngChunk(type: String, data: ByteArray): ByteArray {
        val bb = ByteBuffer.allocate(12 + data.size)
        bb.putInt(data.size)
        bb.put(ascii(type))
        bb.put(data)
        val crc = CRC32()
        crc.update(ascii(type))
        crc.update(data)
        bb.putInt(crc.value.toInt())
        return bb.array()
    }

    @Test
    fun pngLosesTextExifAndTime() {
        val clean = png(testImage())
        val ihdrEnd = 8 + 12 + 13
        val extra = pngChunk("tEXt", ascii("Comment\u0000GPS 51.5N")) +
            pngChunk("iTXt", ascii("XML:com.adobe.xmp\u0000\u0000\u0000\u0000\u0000<x:xmpmeta/>")) +
            pngChunk("zTXt", ascii("Author\u0000\u0000") + byteArrayOf(0x78, 0x9C.toByte(), 3, 0, 0, 0, 0, 1)) +
            pngChunk("eXIf", ascii("MM\u0000*camera")) +
            pngChunk("tIME", byteArrayOf(0x07, 0xEA.toByte(), 7, 14, 10, 22, 31)) +
            pngChunk("gAMA", byteArrayOf(0, 0, 0xB1.toByte(), 0x8F.toByte()))
        val dirty = clean.copyOfRange(0, ihdrEnd) + extra + clean.copyOfRange(ihdrEnd, clean.size) + ascii("trailing junk")
        assertTrue(MetadataStripper.containsMetadata(dirty))
        val stripped = MetadataStripper.strip(dirty)
        val chunks = MetadataStripper.pngChunks(stripped)
        assertFalse(MetadataStripper.containsMetadata(stripped))
        assertTrue("gAMA" in chunks)
        for (t in listOf("tEXt", "iTXt", "zTXt", "eXIf", "tIME")) assertFalse(t in chunks)
        assertEquals("IEND", chunks.last())
        assertFalse(containsText(stripped, "trailing junk"))
        assertContentEquals(pixels(clean), pixels(stripped))
    }

    private fun riffChunk(fourcc: String, data: ByteArray): ByteArray {
        val bb = ByteBuffer.allocate(8 + data.size + (data.size and 1)).order(ByteOrder.LITTLE_ENDIAN)
        bb.put(ascii(fourcc)); bb.putInt(data.size); bb.put(data)
        return bb.array()
    }

    @Test
    fun webpLosesExifAndXmpAndClearsFlags() {
        val vp8x = ByteArray(10).also { it[0] = (0x20 or 0x08 or 0x04).toByte() } // ICC | EXIF | XMP
        val body = ascii("WEBP") + riffChunk("VP8X", vp8x) + riffChunk("ICCP", ByteArray(20) { 1 }) +
            riffChunk("VP8L", ByteArray(31) { (it * 3).toByte() }) + // odd length: padded
            riffChunk("EXIF", ascii("MM\u0000*GPS 51.5N")) + riffChunk("XMP ", ascii("<x:xmpmeta/>")) +
            riffChunk("ZZZZ", ascii("unknown"))
        val dirty = ascii("RIFF") + ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(body.size).array() + body
        assertTrue(MetadataStripper.containsMetadata(dirty))
        val stripped = MetadataStripper.strip(dirty)
        assertEquals(listOf("VP8X", "ICCP", "VP8L"), MetadataStripper.webpChunks(stripped))
        assertEquals(0x20, stripped[20].toInt() and 0xFF, "only the ICC flag should remain")
        val riffSize = ByteBuffer.wrap(stripped, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
        assertEquals(stripped.size - 8, riffSize)
        assertFalse(containsText(stripped, "GPS"))
        assertFalse(MetadataStripper.containsMetadata(stripped))
    }

    @Test
    fun rejectsUnknownFormats() {
        assertFailsWith<IllegalArgumentException> { MetadataStripper.strip(ascii("GIF89a....")) }
    }
}
