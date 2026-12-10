package com.pikasso.core.geometry

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * 2x3 affine matrix mapping (x, y) to (a*x + b*y + c, d*x + e*y + f), the
 * layout OpenCV's warpAffine uses. Pixel centres sit on integer coordinates.
 */
data class Affine(
    val a: Double, val b: Double, val c: Double,
    val d: Double, val e: Double, val f: Double,
) {
    fun mapX(x: Double, y: Double) = a * x + b * y + c
    fun mapY(x: Double, y: Double) = d * x + e * y + f
    fun map(p: Point) = Point(mapX(p.x, p.y), mapY(p.x, p.y))

    /** Maps interleaved (x, y) pairs. */
    fun mapPoints(xy: FloatArray): FloatArray {
        val out = FloatArray(xy.size)
        var i = 0
        while (i < xy.size) {
            val x = xy[i].toDouble()
            val y = xy[i + 1].toDouble()
            out[i] = mapX(x, y).toFloat()
            out[i + 1] = mapY(x, y).toFloat()
            i += 2
        }
        return out
    }

    val determinant get() = a * e - b * d

    /** Uniform scale of a similarity transform (the length a unit vector becomes). */
    val scale get() = hypot(a, d)

    /** Rotation of a similarity transform, in radians, measured as atan2(d, a). */
    val rotation get() = atan2(d, a)

    fun inverse(): Affine {
        val det = determinant
        require(kotlin.math.abs(det) > 1e-12) { "singular affine $this" }
        val ia = e / det
        val ib = -b / det
        val id = -d / det
        val ie = a / det
        return Affine(ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f))
    }

    /** Returns the transform that applies [first] and then this one. */
    fun after(first: Affine) = Affine(
        a * first.a + b * first.d, a * first.b + b * first.e, a * first.c + b * first.f + c,
        d * first.a + e * first.d, d * first.b + e * first.e, d * first.c + e * first.f + f,
    )

    /** Returns the transform that applies this one and then [next]. */
    fun then(next: Affine) = next.after(this)

    fun toFloatArray() = floatArrayOf(a.toFloat(), b.toFloat(), c.toFloat(), d.toFloat(), e.toFloat(), f.toFloat())

    companion object {
        val IDENTITY = Affine(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        fun translate(tx: Double, ty: Double) = Affine(1.0, 0.0, tx, 0.0, 1.0, ty)

        fun scale(s: Double) = Affine(s, 0.0, 0.0, 0.0, s, 0.0)

        fun scale(sx: Double, sy: Double) = Affine(sx, 0.0, 0.0, 0.0, sy, 0.0)

        /** Counter-clockwise rotation in image coordinates (y down) appears clockwise on screen. */
        fun rotate(radians: Double): Affine {
            val cs = cos(radians)
            val sn = sin(radians)
            return Affine(cs, -sn, 0.0, sn, cs, 0.0)
        }

        /** Rotation by [radians] about ([cx], [cy]). */
        fun rotateAbout(radians: Double, cx: Double, cy: Double) =
            translate(cx, cy).after(rotate(radians)).after(translate(-cx, -cy))

        /**
         * InsightFace's `face_align.transform`: scales about [cx],[cy], rotates by
         * [degrees] and centres the result in an [outSize] square.
         */
        fun centreCrop(cx: Double, cy: Double, outSize: Int, scale: Double, degrees: Double): Affine {
            val t = translate(-cx * scale, -cy * scale).after(scale(scale))
            val r = rotate(Math.toRadians(degrees)).after(t)
            return translate(outSize / 2.0, outSize / 2.0).after(r)
        }

        fun fromFloatArray(v: FloatArray) =
            Affine(v[0].toDouble(), v[1].toDouble(), v[2].toDouble(), v[3].toDouble(), v[4].toDouble(), v[5].toDouble())
    }
}

data class Point(val x: Double, val y: Double) {
    operator fun plus(o: Point) = Point(x + o.x, y + o.y)
    operator fun minus(o: Point) = Point(x - o.x, y - o.y)
    operator fun times(s: Double) = Point(x * s, y * s)
    fun length() = hypot(x, y)
}
