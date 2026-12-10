package com.pikasso.app.engine

import android.graphics.Bitmap
import com.pikasso.core.image.PixelImage

/** The pipeline's pixel interface over an ARGB_8888 Bitmap: no copy, region reads and writes only. */
class BitmapImage(val bitmap: Bitmap) : PixelImage {
    init {
        require(bitmap.config == Bitmap.Config.ARGB_8888) { "expected ARGB_8888, got ${bitmap.config}" }
    }

    override val width: Int get() = bitmap.width
    override val height: Int get() = bitmap.height

    override fun getPixels(dst: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        if (w == 0 || h == 0) return
        bitmap.getPixels(dst, offset, stride, x, y, w, h)
    }

    override fun setPixels(src: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        if (w == 0 || h == 0) return
        bitmap.setPixels(src, offset, stride, x, y, w, h)
    }
}
