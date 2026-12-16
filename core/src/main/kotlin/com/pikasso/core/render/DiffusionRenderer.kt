package com.pikasso.core.render

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.pikasso.core.composite.FaceMasker
import com.pikasso.core.composite.FaceParser
import com.pikasso.core.composite.MaskConfig
import com.pikasso.core.face.Attributes
import com.pikasso.core.face.FaceAnalysis
import com.pikasso.core.face.Gender
import com.pikasso.core.face.HeadPose
import com.pikasso.core.identity.FacialHair
import com.pikasso.core.identity.Prng
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.ml.Onnx
import java.io.EOFException
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * CLIP text embeddings of the renderer's fixed prompts, precomputed by
 * tools/export_profile_models.py so the phone never runs a text encoder.
 * Keys are "gender|age|beard|view" plus "negative".
 */
class PromptBank(val tokens: Int, val dim: Int, private val entries: Map<String, FloatArray>) {
    val keys: Set<String> get() = entries.keys

    operator fun get(key: String): FloatArray? = entries[key]

    /** The prompt for a face: its gender, age bucket, beard and view, with fallbacks. */
    fun forFace(attributes: Attributes?, pose: HeadPose, beard: Boolean, male: Boolean? = null): Pair<String, FloatArray> {
        val k = keyFor(attributes, pose, beard, male)
        val parts = k.split('|')
        val candidates = listOf(
            k,
            "${parts[0]}|${parts[1]}|none|${parts[3]}",
            "person|${parts[1]}|none|${parts[3]}",
            "person|young|none|${parts[3]}",
            "person|young|none|profile",
        )
        for (c in candidates) entries[c]?.let { return c to it }
        val any = entries.entries.first { it.key != NEGATIVE }
        return any.key to any.value
    }

    companion object {
        const val NEGATIVE = "negative"
        private const val MAGIC = 0x42504b50 // "PKPB" read little-endian

        /**
         * Without the pipeline's gender decision ([male] null), the classifier
         * must be this sure before the prompt names a gender (it is weakest on
         * profiles).
         */
        const val GENDER_CONFIDENCE = 0.9f

        fun keyFor(attributes: Attributes?, pose: HeadPose, beard: Boolean, male: Boolean? = null): String {
            val p = attributes?.maleProbability
            val gender = when {
                male != null -> if (male) "man" else "woman"
                p == null -> "person"
                p >= GENDER_CONFIDENCE -> "man"
                p <= 1f - GENDER_CONFIDENCE -> "woman"
                else -> "person"
            }
            val age = attributes?.age?.let {
                when {
                    it < 13f -> "child"
                    it < 20f -> "teen"
                    it < 35f -> "young"
                    it < 55f -> "middle"
                    else -> "old"
                }
            } ?: "young"
            val hair = if (beard && gender == "man" && age != "child") "beard" else "none"
            val view = when {
                abs(pose.yaw) >= 55f -> "profile"
                pose.pitch > 25f -> "up"
                pose.pitch < -25f -> "down"
                else -> "threeq"
            }
            return "$gender|$age|$hair|$view"
        }

        fun read(file: File): PromptBank {
            val bytes = file.readBytes()
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(bytes.size >= 20 && buf.getInt(0) == MAGIC) { "${file.name} is not a Pikasso prompt bank" }
            buf.position(4)
            val version = buf.int
            require(version == 1) { "unsupported prompt bank version $version" }
            val count = buf.int
            val tokens = buf.int
            val dim = buf.int
            val entries = LinkedHashMap<String, FloatArray>()
            repeat(count) {
                if (buf.remaining() < 2) throw EOFException("truncated prompt bank")
                val n = buf.short.toInt() and 0xffff
                val key = String(bytes, buf.position(), n, Charsets.UTF_8)
                buf.position(buf.position() + n)
                val v = FloatArray(tokens * dim)
                buf.asFloatBuffer().get(v)
                buf.position(buf.position() + v.size * 4)
                entries[key] = v
            }
            return PromptBank(tokens, dim, entries)
        }
    }
}

/**
 * Latent-consistency sampling with Stable Diffusion 1.5's noise schedule,
 * a straight port of diffusers' LCMScheduler (epsilon prediction,
 * timestep_scaling 10, 50 original steps).
 */
object LcmScheduler {
    const val TRAIN_STEPS = 1000
    const val ORIGIN_STEPS = 50

    val alphasCumprod: DoubleArray by lazy {
        val a = DoubleArray(TRAIN_STEPS)
        val lo = sqrt(0.00085)
        val hi = sqrt(0.012)
        var prod = 1.0
        for (i in 0 until TRAIN_STEPS) {
            val b = lo + (hi - lo) * i / (TRAIN_STEPS - 1)
            prod *= 1.0 - b * b
            a[i] = prod
        }
        a
    }

    /**
     * The timesteps for [steps] steps. With [strength] below 1 sampling starts
     * part-way, from the original image noised to the first timestep, which
     * keeps its pose, gaze and expression (diffusers' set_timesteps(strength)).
     */
    fun timesteps(steps: Int, strength: Float = 1f): IntArray {
        val k = TRAIN_STEPS / ORIGIN_STEPS
        val n = (ORIGIN_STEPS * strength.toDouble() + 1e-6).toInt().coerceIn(1, ORIGIN_STEPS)
        require(steps in 1..n) { "$steps steps do not fit strength $strength" }
        val origin = IntArray(n) { (n - it) * k - 1 } // e.g. 999, 979, ..., 19
        return IntArray(steps) { i -> origin[kotlin.math.floor(i * n.toDouble() / steps).toInt()] }
    }

    /** [x0] noised to timestep [t]: what sampling starts from at strength below 1. */
    fun addNoise(x0: FloatArray, noise: FloatArray, t: Int): FloatArray {
        val a = alphasCumprod[t]
        val sa = sqrt(a)
        val sb = sqrt(1.0 - a)
        return FloatArray(x0.size) { (sa * x0[it] + sb * noise[it]).toFloat() }
    }

    /** Boundary-condition scalings (c_skip, c_out) at timestep [t]. */
    fun scalings(t: Int): Pair<Double, Double> {
        val sigmaData = 0.5
        val st = t * 10.0
        val cSkip = sigmaData * sigmaData / (st * st + sigmaData * sigmaData)
        val cOut = st / sqrt(st * st + sigmaData * sigmaData)
        return cSkip to cOut
    }

    /**
     * One step: [eps] is the UNet's noise prediction for [sample] at [t].
     * Returns the next sample, noised to [prevT] with [noise], or the final
     * denoised latents when [prevT] < 0.
     */
    fun step(sample: FloatArray, eps: FloatArray, t: Int, prevT: Int, noise: FloatArray?): FloatArray {
        val a = alphasCumprod[t]
        val sa = sqrt(a)
        val sb = sqrt(1.0 - a)
        val (cSkip, cOut) = scalings(t)
        val out = FloatArray(sample.size)
        val ap = if (prevT >= 0) alphasCumprod[prevT] else 1.0
        val sap = sqrt(ap)
        val sbp = sqrt(1.0 - ap)
        for (i in sample.indices) {
            val x0 = (sample[i] - sb * eps[i]) / sa
            val den = cOut * x0 + cSkip * sample[i]
            out[i] = if (prevT >= 0) (sap * den + sbp * noise!![i]).toFloat() else den.toFloat()
        }
        return out
    }
}

data class DiffusionConfig(
    /** LCM steps; 4 is usable, 6 to 8 look better. */
    val steps: Int = 6,
    /**
     * How much of the face is redrawn, per escalation level: below 1 the
     * original's pose, gaze, expression and lighting carry through; 1 starts
     * from pure noise. Escalation (when the face still resembles the
     * original) moves along this list.
     */
    val strengths: List<Float> = listOf(0.9f, 1f, 1f),
    /** Classifier-free guidance; 1 means none (one UNet pass per step, what LCM is made for). */
    val guidance: Float = 1f,
    /** Crop side over face size: enough hair, ear, neck and background for the model to fit the face in. */
    val margin: Double = 1.9,
    /** How far past the original face outline the new face may go, as a fraction of the crop. */
    val grow: Float = 0.025f,
    /** Handles faces InSwapper does not: beyond these angles. */
    val minYaw: Float = 60f,
    val minPitch: Float = 40f,
)

/**
 * The profile path: Stable Diffusion 1.5 inpainting of the face region only,
 * conditioned on the new identity through IP-Adapter-FaceID (the target
 * ArcFace embedding) and on a prompt that keeps gender, age bracket, beard and
 * view. Hair, ears, neck, the glasses frames and anything in front of the
 * face are outside the mask and stay original; a beard is redrawn (the prompt
 * asks for one), because in profile the original beard is so much of what
 * shows that keeping it would keep the face recognisable. The surrounding context
 * makes the new face match pose and light. Few-step LCM sampling keeps it to
 * six UNet passes. Deterministic for a given seed.
 */
class DiffusionProfileRenderer(
    private val env: OrtEnvironment,
    private val unet: () -> OrtSession,
    private val vaeEncoder: () -> OrtSession,
    private val vaeDecoder: () -> OrtSession,
    private val faceIdProjection: () -> OrtSession,
    private val prompts: PromptBank,
    private val masker: FaceMasker,
    val config: DiffusionConfig = DiffusionConfig(),
) : FaceRenderer {

    override val id = "diffusion_inpaint"

    /** Each candidate costs a full diffusion run, so the search tries only a few per round. */
    override val maxCandidates = 3

    override fun accepts(face: FaceAnalysis) = abs(face.pose.yaw) > config.minYaw || abs(face.pose.pitch) > config.minPitch

    override fun workSpace(face: FaceAnalysis) = WorkSpace.boxCentred(face, SIZE, config.margin)

    override fun render(request: RenderRequest): RenderedFace {
        val face = request.face
        val space = workSpace(face)
        val crop = space.read(request.image)
        val keypoints = keypointsIn(space, face)
        val traits = request.traits
        // The beard is drawn anew from the prompt rather than kept: in profile it is much of what
        // shows of the face, and keeping it would leave the face recognisable.
        val masks = inpaintMasks(crop, request.strength, keypoints, keepBeard = false, outline = outlineIn(space, face))
        // The prompt draws a beard from scratch, so only an unmistakable one counts here (a chin
        // shadow is enough for the pipeline to keep a beard, not to draw one).
        val beard = (traits?.beardScore ?: masks.beardScore)?.let { it > FacialHair.STRONG } == true && traits?.male != false
        val (promptKey, text) = prompts.forFace(face.attributes, face.pose, beard, traits?.takeIf { it.genderCertain }?.male)

        // Masked image (generated area set to grey) -> latents.
        val image = FloatArray(3 * PLANE)
        for (c in 0 until 3) for (i in 0 until PLANE) {
            image[c * PLANE + i] = if (masks.pixel.data[i] > 0.5f) 0f else crop.data[c * PLANE + i] / 127.5f - 1f
        }
        val imageShape = longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())
        val masked = Onnx.runSingle(env, vaeEncoder(), image, imageShape)[0]
        val tokens = Onnx.runSingle(env, faceIdProjection(), request.target, longArrayOf(1, request.target.size.toLong()))[0]

        val rng = Prng(request.seed * 1_000_003L + face.index * 7919L + request.strength * 104_729L + 17L)
        val strength = config.strengths[request.strength.coerceIn(0, config.strengths.size - 1)]
        val ts = LcmScheduler.timesteps(config.steps, strength)
        val start = FloatArray(LATENT) { rng.nextGaussian().toFloat() }
        var latents = if (strength >= 1f) start else {
            val full = FloatArray(3 * PLANE) { crop.data[it] / 127.5f - 1f }
            LcmScheduler.addNoise(Onnx.runSingle(env, vaeEncoder(), full, imageShape)[0], start, ts[0])
        }
        debug { "diffusion face ${face.index}: prompt $promptKey, strength $strength, mask ${FaceMasker.count(masks.pixel)} px" }
        for ((i, t) in ts.withIndex()) {
            val tStep = System.nanoTime()
            val eps = predict(latents, masks.latent, masked, t, text, tokens)
            debug { "  diffusion step ${i + 1}/${ts.size}: ${(System.nanoTime() - tStep) / 1_000_000} ms" }
            val prev = if (i + 1 < ts.size) ts[i + 1] else -1
            val noise = if (prev >= 0) FloatArray(LATENT) { rng.nextGaussian().toFloat() } else null
            latents = LcmScheduler.step(latents, eps, t, prev, noise)
        }
        val decoded = Onnx.runSingle(env, vaeDecoder(), latents, longArrayOf(1, 4, LAT.toLong(), LAT.toLong()))[0]
        val out = FloatImage(SIZE, SIZE, 3, FloatArray(3 * PLANE) { ((decoded[it] + 1f) * 127.5f).coerceIn(0f, 255f) })
        val result = crop.copy().blendFrom(out, masks.coverage)
        return RenderedFace(space, result, masks.coverage, id, needsRestore = false, ownsMask = true)
    }

    private fun predict(latents: FloatArray, mask: FloatArray, masked: FloatArray, t: Int, text: FloatArray, tokens: FloatArray): FloatArray {
        val s = unet()
        val batch = if (config.guidance > 1f) 2 else 1
        val sample = FloatArray(batch * 9 * LAT_PLANE)
        for (b in 0 until batch) {
            val o = b * 9 * LAT_PLANE
            System.arraycopy(latents, 0, sample, o, LATENT)
            System.arraycopy(mask, 0, sample, o + LATENT, LAT_PLANE)
            System.arraycopy(masked, 0, sample, o + LATENT + LAT_PLANE, LATENT)
        }
        val textIn: FloatArray
        val tokIn: FloatArray
        if (batch == 2) {
            val neg = prompts[PromptBank.NEGATIVE] ?: FloatArray(text.size)
            textIn = neg + text
            tokIn = Onnx.runSingle(env, faceIdProjection(), FloatArray(512), longArrayOf(1, 512))[0] + tokens
        } else {
            textIn = text
            tokIn = tokens
        }
        val inputs = mapOf(
            "sample" to Onnx.tensor(env, sample, batch.toLong(), 9, LAT.toLong(), LAT.toLong()),
            "timestep" to Onnx.tensor(env, floatArrayOf(t.toFloat()), 1),
            "text_embeds" to Onnx.tensor(env, textIn, batch.toLong(), prompts.tokens.toLong(), prompts.dim.toLong()),
            "faceid_tokens" to Onnx.tensor(env, tokIn, batch.toLong(), (tokIn.size / batch / prompts.dim).toLong(), prompts.dim.toLong()),
        )
        val eps = Onnx.run(s, inputs).values.first()
        if (batch == 1) return eps
        val g = config.guidance
        return FloatArray(LATENT) { i -> eps[i] + g * (eps[LATENT + i] - eps[i]) }
    }

    internal class Masks(
        val pixel: FloatImage,
        val latent: FloatArray,
        val coverage: FloatImage,
        val labels: ByteArray?,
        val beardScore: Float?,
    )

    /**
     * The area to regenerate: the face itself from parsing (skin, brows,
     * eyes, nose, lips, lenses; never hair, ears or occluders), grown a little
     * past its outline so the new profile line can differ, snapped to the
     * 8-pixel latent grid. The glasses frames and, with [keepBeard], the
     * beard are cut out of it and out of the feathered paste coverage, so
     * the originals stay.
     */
    internal fun inpaintMasks(
        crop: FloatImage, level: Int, keypoints: FloatArray? = null, keepBeard: Boolean = false,
        /** The face's outline from its 68 landmarks, in crop pixels (x, y pairs), when known. */
        outline: FloatArray? = null,
    ): Masks {
        val eyes = keypoints?.let { floatArrayOf(it[0], it[1], it[2], it[3]) }
        val fm = masker.build(crop, FloatImage.mask(SIZE, SIZE, 1f), MaskConfig(size = 0f, softness = 0f), aligned = false, eyes = eyes)
        // Parsing is weakest on profiles (cheeks in shadow come back as hair or background). When
        // it finds much less face than the landmark outline holds, the outline, where nothing
        // covers it, is regenerated too. Otherwise the parse wins: the outline would also take
        // in a beard parsed as hair and light falling across the cheek, which look patched.
        val outlineMask = outline?.let { polygonMask(convexHull(it), SIZE) }
        fm.visibility?.let { vis -> outlineMask?.let { h -> for (i in 0 until PLANE) if (vis.data[i] < 0.5f) h.data[i] = 0f } }
        val hull = outlineMask?.takeIf { FaceMasker.count(fm.alpha) < OUTLINE_FALLBACK * FaceMasker.count(it) }
        val hair = if (fm.labels != null && keypoints != null) FacialHair.analyse(crop, fm.labels, keypoints) else null
        // What must stay original even where the grown mask reaches: frames, and the beard when kept.
        val keep = FloatImage(SIZE, SIZE, 1)
        fm.frames?.let { f -> for (i in 0 until PLANE) keep.data[i] = f.data[i] }
        if (keepBeard && hair != null) for (i in 0 until PLANE) keep.data[i] = max(keep.data[i], hair.mask.data[i])
        var region = FloatImage(SIZE, SIZE, 1)
        for (i in 0 until PLANE) region.data[i] = if (fm.alpha.data[i] > 0.5f || (hull != null && hull.data[i] > 0.5f)) 1f else 0f
        if (FaceMasker.count(region) < PLANE / 60) {
            // Parsing found almost no face (very dark, tiny or odd): fall back to an ellipse.
            region = FloatImage(SIZE, SIZE, 1)
            val r = SIZE / config.margin.toFloat() / 2f
            for (y in 0 until SIZE) for (x in 0 until SIZE) {
                val dx = (x - SIZE / 2f) / (r * 0.85f)
                val dy = (y - SIZE / 2f) / (r * 1.05f)
                region.data[y * SIZE + x] = if (dx * dx + dy * dy <= 1f) 1f else 0f
            }
        }
        // The parser's region ends at the frames; the lenses inside are face too.
        fm.frames?.let { f -> for (i in 0 until PLANE) if (f.data[i] > 0.05f) region.data[i] = 1f }
        val grow = ((config.grow + 0.02f * level) * SIZE).roundToInt()
        if (grow > 0) region = ImageOps.dilate(region, grow)
        // Growing lets the profile line change, but never into what must stay original
        // (inside the landmark outline the face is the face, whatever the parser says).
        fm.labels?.let { labels ->
            for (i in 0 until PLANE) if (labels[i].toInt() in KEEP && (hull == null || hull.data[i] < 0.5f)) region.data[i] = 0f
        }
        for (i in 0 until PLANE) if (keep.data[i] > 0.5f) region.data[i] = 0f
        // Latent mask: an 8x8 block is regenerated when a quarter of it is face.
        val latent = FloatArray(LAT_PLANE)
        val pixel = FloatImage(SIZE, SIZE, 1)
        for (by in 0 until LAT) for (bx in 0 until LAT) {
            var n = 0
            for (y in by * 8 until by * 8 + 8) for (x in bx * 8 until bx * 8 + 8) if (region.data[y * SIZE + x] > 0.5f) n++
            val on = n >= 16
            latent[by * LAT + bx] = if (on) 1f else 0f
            if (on) for (y in by * 8 until by * 8 + 8) for (x in bx * 8 until bx * 8 + 8) pixel.data[y * SIZE + x] = 1f
        }
        // Feather inside the generated area only, so nothing ungenerated is ever pasted.
        val feather = max(2, SIZE / 96)
        val inner = ImageOps.erode(pixel, feather)
        val coverage = ImageOps.gaussianBlur(inner, feather / 1.5f)
        for (i in 0 until PLANE) coverage.data[i] = minOf(coverage.data[i], pixel.data[i]) * (1f - keep.data[i])
        debug {
            "  masks: face ${FaceMasker.count(fm.alpha)} px, frames ${fm.frames?.let { FaceMasker.count(it) } ?: 0} px, " +
                "beard ${if (keepBeard) hair?.mask?.let { FaceMasker.count(it) } ?: 0 else 0} px, kept ${FaceMasker.count(keep)} px, " +
                "generated ${FaceMasker.count(pixel)} px, pasted ${FaceMasker.count(coverage)} px"
        }
        return Masks(pixel, latent, coverage, fm.labels, hair?.score)
    }

    /** The 68 landmarks' x, y in work-space pixels, or null without landmarks. */
    private fun outlineIn(space: WorkSpace, face: FaceAnalysis): FloatArray? {
        val lm = face.landmarks68 ?: return null
        val m = space.toWork
        return FloatArray(68 * 2) { i ->
            val x = lm[(i / 2) * 3].toDouble()
            val y = lm[(i / 2) * 3 + 1].toDouble()
            (if (i % 2 == 0) m.mapX(x, y) else m.mapY(x, y)).toFloat()
        }
    }

    private fun keypointsIn(space: WorkSpace, face: FaceAnalysis): FloatArray {
        val k = face.keypoints
        val m = space.toWork
        return FloatArray(10) { i ->
            val x = k[i - i % 2].toDouble()
            val y = k[i - i % 2 + 1].toDouble()
            (if (i % 2 == 0) m.mapX(x, y) else m.mapY(x, y)).toFloat()
        }
    }

    private fun debug(message: () -> String) = com.pikasso.core.Diagnostics.log(message)

    companion object {
        /** Convex hull (monotone chain) of x, y pairs, counter-clockwise, as x, y pairs. */
        internal fun convexHull(xy: FloatArray): FloatArray {
            val pts = (0 until xy.size / 2).map { xy[it * 2] to xy[it * 2 + 1] }.distinct().sortedWith(compareBy({ it.first }, { it.second }))
            if (pts.size < 3) return pts.flatMap { listOf(it.first, it.second) }.toFloatArray()
            fun cross(o: Pair<Float, Float>, a: Pair<Float, Float>, b: Pair<Float, Float>) =
                (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first)
            val lower = ArrayList<Pair<Float, Float>>()
            for (p in pts) { while (lower.size >= 2 && cross(lower[lower.size - 2], lower.last(), p) <= 0f) lower.removeAt(lower.size - 1); lower += p }
            val upper = ArrayList<Pair<Float, Float>>()
            for (p in pts.asReversed()) { while (upper.size >= 2 && cross(upper[upper.size - 2], upper.last(), p) <= 0f) upper.removeAt(upper.size - 1); upper += p }
            return (lower.dropLast(1) + upper.dropLast(1)).flatMap { listOf(it.first, it.second) }.toFloatArray()
        }

        /** 1 inside a convex polygon (x, y pairs, either winding), on a [size] square. */
        internal fun polygonMask(poly: FloatArray, size: Int): FloatImage {
            val m = FloatImage(size, size, 1)
            val n = poly.size / 2
            if (n < 3) return m
            val x0 = poly.filterIndexed { i, _ -> i % 2 == 0 }.min().toInt().coerceIn(0, size - 1)
            val x1 = poly.filterIndexed { i, _ -> i % 2 == 0 }.max().toInt().coerceIn(0, size - 1)
            val y0 = poly.filterIndexed { i, _ -> i % 2 == 1 }.min().toInt().coerceIn(0, size - 1)
            val y1 = poly.filterIndexed { i, _ -> i % 2 == 1 }.max().toInt().coerceIn(0, size - 1)
            for (y in y0..y1) for (x in x0..x1) {
                var pos = false
                var neg = false
                for (k in 0 until n) {
                    val ax = poly[k * 2]; val ay = poly[k * 2 + 1]
                    val bx = poly[(k + 1) % n * 2]; val by = poly[(k + 1) % n * 2 + 1]
                    val c = (bx - ax) * (y + 0.5f - ay) - (by - ay) * (x + 0.5f - ax)
                    if (c > 0f) pos = true else if (c < 0f) neg = true
                }
                if (!(pos && neg)) m.data[y * size + x] = 1f
            }
            return m
        }

        /** Parsing must find at least this share of the landmark outline as face, or the outline is used. */
        const val OUTLINE_FALLBACK = 0.5f

        /** Parsed classes the inpainting never touches, even where the grown mask reaches (glasses frames are kept separately). */
        val KEEP = setOf(FaceParser.HAIR, FaceParser.HAT, FaceParser.L_EAR, FaceParser.R_EAR, FaceParser.EARRING)

        const val SIZE = 512
        const val LAT = SIZE / 8
        const val PLANE = SIZE * SIZE
        const val LAT_PLANE = LAT * LAT
        const val LATENT = 4 * LAT_PLANE
    }
}
