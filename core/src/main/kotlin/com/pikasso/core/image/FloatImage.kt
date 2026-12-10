package com.pikasso.core.image

/**
 * Planar float image: channel c, row y, column x lives at
 * data[c * width * height + y * width + x]. RGB images hold 0..255, masks 0..1.
 * Planar layout matches the NCHW tensors the models take, so feeding a crop to
 * ONNX Runtime is a straight copy with a normalisation.
 */
class FloatImage(
    val width: Int,
    val height: Int,
    val channels: Int,
    val data: FloatArray = FloatArray(width * height * channels),
) {
    init {
        require(width > 0 && height > 0 && channels > 0) { "bad shape ${width}x${height}x$channels" }
        require(data.size == width * height * channels) { "data size ${data.size} != ${width}x${height}x$channels" }
    }

    val plane get() = width * height

    operator fun get(c: Int, x: Int, y: Int) = data[c * plane + y * width + x]

    operator fun set(c: Int, x: Int, y: Int, v: Float) {
        data[c * plane + y * width + x] = v
    }

    fun copy() = FloatImage(width, height, channels, data.copyOf())

    fun channel(c: Int): FloatImage = FloatImage(width, height, 1, data.copyOfRange(c * plane, (c + 1) * plane))

    fun fill(v: Float): FloatImage {
        data.fill(v); return this
    }

    fun clamp(lo: Float, hi: Float): FloatImage {
        for (i in data.indices) data[i] = data[i].coerceIn(lo, hi)
        return this
    }

    /** Per-pixel blend: this * (1 - m) + other * m, with a single-channel mask. */
    fun blendFrom(other: FloatImage, mask: FloatImage): FloatImage {
        require(other.width == width && other.height == height && other.channels == channels)
        require(mask.width == width && mask.height == height && mask.channels == 1)
        val p = plane
        for (c in 0 until channels) {
            val o = c * p
            for (i in 0 until p) {
                val m = mask.data[i]
                if (m <= 0f) continue
                data[o + i] = data[o + i] + (other.data[o + i] - data[o + i]) * m
            }
        }
        return this
    }

    /** Blend with a constant weight. */
    fun mixWith(other: FloatImage, weight: Float): FloatImage {
        require(other.data.size == data.size)
        for (i in data.indices) data[i] = data[i] + (other.data[i] - data[i]) * weight
        return this
    }

    fun mean(c: Int = 0): Double {
        var s = 0.0
        val o = c * plane
        for (i in 0 until plane) s += data[o + i]
        return s / plane
    }

    companion object {
        fun mask(width: Int, height: Int, value: Float = 0f) = FloatImage(width, height, 1).fill(value)
    }
}
