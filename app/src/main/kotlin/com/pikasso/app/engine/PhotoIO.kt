package com.pikasso.app.engine

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import com.pikasso.app.data.OutputFormat
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.argb
import com.pikasso.core.privacy.MetadataStripper
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.util.UUID
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Decoding, encoding and saving photos. Every saved file goes through [MetadataStripper]. */
object PhotoIO {
    const val ALBUM = "Pikasso"

    /**
     * Decodes to a mutable sRGB ARGB_8888 bitmap with the EXIF rotation applied
     * (ImageDecoder does that), scaled down when above [maxPixels] (0 = never).
     * Falls back to smaller sizes if memory runs out on a very large photo.
     */
    fun decode(source: ImageDecoder.Source, maxPixels: Long): Bitmap {
        var limit = maxPixels
        while (true) {
            try {
                return decodeOnce(source, limit)
            } catch (e: OutOfMemoryError) {
                limit = if (limit == 0L || limit > 50_000_000L) 50_000_000L else limit / 2
                if (limit < 4_000_000L) throw IOException("photo too large to open", e)
                System.gc()
            }
        }
    }

    fun decode(context: Context, uri: Uri, maxPixels: Long) = decode(ImageDecoder.createSource(context.contentResolver, uri), maxPixels)

    fun decode(file: File, maxPixels: Long) = decode(ImageDecoder.createSource(file), maxPixels)

    private fun decodeOnce(source: ImageDecoder.Source, maxPixels: Long): Bitmap {
        val bmp = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = true
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
            val px = info.size.width.toLong() * info.size.height
            if (maxPixels > 0 && px > maxPixels) {
                val s = sqrt(maxPixels.toDouble() / px)
                decoder.setTargetSize(max(1, (info.size.width * s).toInt()), max(1, (info.size.height * s).toInt()))
            }
        }
        // An HDR photo's gain map is a picture of the original scene; it must never reach the output.
        bmp.gainmap = null
        if (bmp.config == Bitmap.Config.ARGB_8888 && bmp.isMutable) return bmp
        return bmp.copy(Bitmap.Config.ARGB_8888, true).also { bmp.recycle() }
    }

    /** A small bitmap for grids and thumbnails, longest side [size]. */
    fun thumbnail(source: ImageDecoder.Source, size: Int): Bitmap =
        ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val s = size.toDouble() / max(info.size.width, info.size.height)
            if (s < 1) decoder.setTargetSize(max(1, (info.size.width * s).roundToInt()), max(1, (info.size.height * s).roundToInt()))
        }

    /**
     * Encodes and strips every metadata block (EXIF, GPS, XMP, IPTC, maker
     * notes, thumbnails, timestamps); only the colour profile survives. The
     * check afterwards makes a leak a hard failure instead of a silent one.
     */
    fun encode(bitmap: Bitmap, format: OutputFormat, quality: Int): ByteArray {
        bitmap.gainmap = null
        val out = ByteArrayOutputStream(max(1 shl 20, bitmap.width * bitmap.height / 3))
        val q = quality.coerceIn(50, 100)
        val ok = when (format) {
            OutputFormat.JPEG -> bitmap.compress(Bitmap.CompressFormat.JPEG, q, out)
            OutputFormat.PNG -> bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            OutputFormat.WEBP -> bitmap.compress(
                if (q >= 100) Bitmap.CompressFormat.WEBP_LOSSLESS else Bitmap.CompressFormat.WEBP_LOSSY, q, out,
            )
        }
        if (!ok) throw IOException("could not encode the photo")
        val clean = MetadataStripper.strip(out.toByteArray())
        check(!MetadataStripper.containsMetadata(clean)) { "metadata still present after stripping" }
        return clean
    }

    /** Saves into Pictures/Pikasso under a random name (no dates, no original file name). */
    fun saveToGallery(context: Context, bytes: ByteArray, format: OutputFormat): Uri {
        val name = "Pikasso_${UUID.randomUUID().toString().take(8)}.${format.extension}"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, format.mime)
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$ALBUM")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY), values)
            ?: throw IOException("could not create a gallery entry")
        try {
            resolver.openOutputStream(uri)?.use { it.write(bytes) } ?: throw IOException("could not write to the gallery")
            resolver.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
        return uri
    }

    /** Copies a picked or shared photo into app storage, so the job never depends on a temporary permission. */
    fun copyIn(context: Context, uri: Uri, dest: File): File {
        dest.parentFile?.mkdirs()
        val input = context.contentResolver.openInputStream(uri) ?: throw IOException("cannot read $uri")
        input.use { i -> dest.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
        return dest
    }

    fun displayName(context: Context, uri: Uri): String? = runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull()

    /** RGB float image (0..255) to a bitmap, for face thumbnails. */
    fun toBitmap(img: FloatImage): Bitmap {
        val p = img.plane
        val px = IntArray(p) { i -> argb(img.data[i], img.data[p + i], img.data[2 * p + i]) }
        return Bitmap.createBitmap(px, img.width, img.height, Bitmap.Config.ARGB_8888)
    }

    fun png(bitmap: Bitmap): ByteArray = ByteArrayOutputStream().also { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()

    fun jpeg(bitmap: Bitmap, quality: Int = 85): ByteArray =
        ByteArrayOutputStream().also { bitmap.compress(Bitmap.CompressFormat.JPEG, quality, it) }.toByteArray()
}
