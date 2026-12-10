package com.pikasso.core.e2e

import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.IntArrayImage
import com.pikasso.core.image.PixelImage
import com.pikasso.core.image.argb
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.IIOImage
import javax.imageio.ImageIO
import javax.imageio.ImageWriteParam

/** Desktop image I/O for tests and the test-set runner (javax.imageio). */
object DesktopImages {
    fun read(file: File): IntArrayImage {
        val img = ImageIO.read(file) ?: error("cannot decode $file")
        val w = img.width
        val h = img.height
        val px = IntArray(w * h)
        img.getRGB(0, 0, w, h, px, 0, w)
        return IntArrayImage(w, h, px)
    }

    fun toBuffered(img: PixelImage): BufferedImage {
        val out = BufferedImage(img.width, img.height, BufferedImage.TYPE_INT_RGB)
        val px = IntArray(img.width * img.height)
        img.getPixels(px, 0, img.width, 0, 0, img.width, img.height)
        out.setRGB(0, 0, img.width, img.height, px, 0, img.width)
        return out
    }

    fun toBuffered(f: FloatImage): BufferedImage {
        val out = BufferedImage(f.width, f.height, BufferedImage.TYPE_INT_RGB)
        val p = f.plane
        for (y in 0 until f.height) for (x in 0 until f.width) {
            val i = y * f.width + x
            val rgb = if (f.channels == 1) {
                val v = f.data[i] * 255f
                argb(v, v, v)
            } else argb(f.data[i], f.data[p + i], f.data[2 * p + i])
            out.setRGB(x, y, rgb)
        }
        return out
    }

    fun writeJpeg(img: BufferedImage, file: File, quality: Float = 0.92f) {
        file.parentFile?.mkdirs()
        val writer = ImageIO.getImageWritersByFormatName("jpeg").next()
        val param = writer.defaultWriteParam
        param.compressionMode = ImageWriteParam.MODE_EXPLICIT
        param.compressionQuality = quality
        file.outputStream().use { os ->
            ImageIO.createImageOutputStream(os).use { ios ->
                writer.output = ios
                writer.write(null, IIOImage(img, null, null), param)
            }
        }
        writer.dispose()
    }

    fun writePng(img: BufferedImage, file: File) {
        file.parentFile?.mkdirs()
        ImageIO.write(img, "png", file)
    }
}
