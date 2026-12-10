package com.pikasso.core.image

/**
 * A full-resolution 8-bit image addressed the way android.graphics.Bitmap is:
 * packed ARGB ints read and written by rectangle.
 *
 * The pipeline never asks for the whole picture at once. A 50 MP photo is
 * 200 MB of pixels, so the app wraps its Bitmap directly and every stage reads
 * only the rows or the face region it needs.
 */
interface PixelImage {
    val width: Int
    val height: Int

    fun getPixels(dst: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int)

    fun setPixels(src: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int)
}

/** A [PixelImage] held in an IntArray. Used on the desktop and in tests. */
class IntArrayImage(
    override val width: Int,
    override val height: Int,
    val pixels: IntArray = IntArray(width * height),
) : PixelImage {

    init {
        require(width > 0 && height > 0) { "empty image ${width}x$height" }
        require(pixels.size >= width * height) { "pixel buffer too small" }
    }

    override fun getPixels(dst: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        checkRect(x, y, w, h)
        for (row in 0 until h) {
            System.arraycopy(pixels, (y + row) * width + x, dst, offset + row * stride, w)
        }
    }

    override fun setPixels(src: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        checkRect(x, y, w, h)
        for (row in 0 until h) {
            System.arraycopy(src, offset + row * stride, pixels, (y + row) * width + x, w)
        }
    }

    fun copy(): IntArrayImage = IntArrayImage(width, height, pixels.copyOf())

    private fun checkRect(x: Int, y: Int, w: Int, h: Int) {
        require(x >= 0 && y >= 0 && w >= 0 && h >= 0 && x + w <= width && y + h <= height) {
            "rect ($x,$y ${w}x$h) outside ${width}x$height"
        }
    }

    companion object {
        fun copyOf(src: PixelImage): IntArrayImage {
            val out = IntArrayImage(src.width, src.height)
            src.getPixels(out.pixels, 0, src.width, 0, 0, src.width, src.height)
            return out
        }
    }
}

/** Integer rectangle, x2/y2 exclusive. */
data class IntRect(val x: Int, val y: Int, val x2: Int, val y2: Int) {
    val width get() = x2 - x
    val height get() = y2 - y
    val isEmpty get() = width <= 0 || height <= 0

    fun intersect(o: IntRect) = IntRect(maxOf(x, o.x), maxOf(y, o.y), minOf(x2, o.x2), minOf(y2, o.y2))

    companion object {
        fun ofImage(img: PixelImage) = IntRect(0, 0, img.width, img.height)
    }
}

inline fun red(argb: Int) = (argb shr 16) and 0xFF
inline fun green(argb: Int) = (argb shr 8) and 0xFF
inline fun blue(argb: Int) = argb and 0xFF

fun argb(r: Float, g: Float, b: Float): Int {
    val ri = (r + 0.5f).toInt().coerceIn(0, 255)
    val gi = (g + 0.5f).toInt().coerceIn(0, 255)
    val bi = (b + 0.5f).toInt().coerceIn(0, 255)
    return (0xFF shl 24) or (ri shl 16) or (gi shl 8) or bi
}

/** Reads a rectangle of [img] into a planar RGB [FloatImage] (values 0..255). */
fun PixelImage.readRegion(rect: IntRect): FloatImage {
    val r = rect.intersect(IntRect.ofImage(this))
    require(!r.isEmpty) { "region $rect outside image ${width}x$height" }
    val w = r.width
    val h = r.height
    val buf = IntArray(w)
    val out = FloatImage(w, h, 3)
    val plane = w * h
    for (row in 0 until h) {
        getPixels(buf, 0, w, r.x, r.y + row, w, 1)
        val base = row * w
        for (col in 0 until w) {
            val p = buf[col]
            out.data[base + col] = red(p).toFloat()
            out.data[plane + base + col] = green(p).toFloat()
            out.data[2 * plane + base + col] = blue(p).toFloat()
        }
    }
    return out
}

/** Writes a planar RGB [FloatImage] into the image at (x, y). */
fun PixelImage.writeRegion(src: FloatImage, x: Int, y: Int) {
    require(src.channels == 3)
    val w = src.width
    val h = src.height
    val plane = w * h
    val buf = IntArray(w)
    for (row in 0 until h) {
        val base = row * w
        for (col in 0 until w) {
            buf[col] = argb(src.data[base + col], src.data[plane + base + col], src.data[2 * plane + base + col])
        }
        setPixels(buf, 0, w, x, y + row, w, 1)
    }
}
