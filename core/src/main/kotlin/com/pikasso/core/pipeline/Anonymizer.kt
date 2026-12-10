package com.pikasso.core.pipeline

import com.pikasso.core.composite.Compositor
import com.pikasso.core.composite.FaceLayer
import com.pikasso.core.composite.FaceMask
import com.pikasso.core.composite.FaceMasker
import com.pikasso.core.composite.LayerKind
import com.pikasso.core.detect.DetectOptions
import com.pikasso.core.detect.FaceDetector
import com.pikasso.core.face.Attributes
import com.pikasso.core.face.FaceAnalysis
import com.pikasso.core.face.HeadPose
import com.pikasso.core.geometry.Affine
import com.pikasso.core.geometry.Box
import com.pikasso.core.identity.AttributeEstimator
import com.pikasso.core.identity.Embeddings
import com.pikasso.core.identity.FacialHair
import com.pikasso.core.identity.FaceEmbedder
import com.pikasso.core.identity.IdentityMixer
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.IntArrayImage
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.PixelImage
import com.pikasso.core.pose.KeypointPoseEstimator
import com.pikasso.core.pose.PoseEstimator
import com.pikasso.core.pose.PoseResult
import com.pikasso.core.render.RenderRequest
import com.pikasso.core.render.RenderedFace
import com.pikasso.core.render.RendererRouter
import com.pikasso.core.render.WorkSpace
import com.pikasso.core.restore.FaceRestorer
import com.pikasso.core.restore.RestorerKind
import com.pikasso.core.verify.IdentityVerifier
import com.pikasso.core.verify.Verdict
import kotlin.math.abs
import kotlin.math.max

/** The swappable stages. Build one with [PipelineFactory] or by hand in tests. */
class PipelineModels(
    val detector: FaceDetector,
    val pose: PoseEstimator,
    val embedder: FaceEmbedder,
    val attributes: AttributeEstimator?,
    val renderers: RendererRouter,
    val restorers: Map<RestorerKind, FaceRestorer>,
    val masker: FaceMasker,
    val verifier: IdentityVerifier,
)

data class PipelineConfig(
    val detect: DetectOptions = DetectOptions(),
    /** A face passes when its similarity to the original is below this. */
    val passThreshold: Float = 0.30f,
    /**
     * Escalation keeps going while a face is at or above this, aiming for "not
     * matched" rather than scraping under [passThreshold]; after the last
     * escalation anything below [passThreshold] is accepted.
     */
    val targetSimilarity: Float = 0.25f,
    /** Re-renders with a bigger change before falling back to blur. */
    val maxEscalations: Int = 2,
    /** Seeded candidates tried for "Keep gender & age". */
    val candidates: Int = 16,
    val ageTolerance: Float = 6f,
)

/** Progress callback: stage name and 0..1 overall progress. */
fun interface ProgressListener {
    fun onProgress(stage: String, fraction: Float)
}

class CancelledException : RuntimeException("cancelled")

/** Outcome for one face. */
data class FaceOutcome(
    val index: Int,
    val box: Box,
    val pose: HeadPose,
    val renderer: String,
    val similarity: Float,
    val redetected: Boolean,
    /** Renders tried: 1 means the first one passed. */
    val attempts: Int,
    /** True when no render passed and the face was blurred instead. */
    val blurred: Boolean,
    val original: Attributes?,
    val rendered: Attributes?,
    val candidate: Int,
    val thetaDeg: Float,
    val target: FloatArray,
    val skipped: Boolean = false,
) {
    val verdict get() = Verdict.of(similarity)
    val flagged get() = blurred
}

class AnonymizeResult(
    val faces: List<FaceOutcome>,
    /** The identity to lock into a preset (same-fake mode, or the main face otherwise). */
    val lockedTarget: FloatArray?,
    /** Index of the largest face, the one the preset thumbnail shows. */
    val primaryFace: Int?,
    val timingsMs: Map<String, Long>,
) {
    val allPassed get() = faces.all { it.skipped || it.blurred || it.verdict != Verdict.RECOGNISABLE }
    val worstSimilarity get() = faces.filter { !it.skipped }.maxOfOrNull { it.similarity }
}

/**
 * A photo with its faces analysed once. The setup screen re-renders the same
 * photo every time a slider is released, so analysis and intermediate results
 * are kept here and reused.
 */
class PreparedPhoto(val image: PixelImage, val faces: List<FaceAnalysis>) {
    internal val renders = LruCache<String, RenderedFace>(48)
    internal val restores = LruCache<String, FloatImage>(48)
    internal val masks = LruCache<String, FaceMask>(32)
}

internal class LruCache<K, V>(private val capacity: Int) {
    private val map = object : LinkedHashMap<K, V>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<K, V>?) = size > capacity
    }

    @Synchronized fun get(key: K): V? = map[key]

    @Synchronized fun put(key: K, value: V) {
        map[key] = value
    }

    @Synchronized fun getOrPut(key: K, make: () -> V): V = map[key] ?: make().also { map[key] = it }
}

/**
 * The whole anonymisation: detect, analyse, pick new identities, render,
 * restore, composite, verify, escalate, and blur whatever still fails.
 */
class Anonymizer(val models: PipelineModels, val config: PipelineConfig = PipelineConfig()) {

    // ---- analysis ----------------------------------------------------------------

    fun prepare(image: PixelImage, progress: ProgressListener? = null, cancel: () -> Boolean = { false }): PreparedPhoto {
        progress?.onProgress("Finding faces", 0.02f)
        val detections = models.detector.detect(image, config.detect)
        val faces = ArrayList<FaceAnalysis>()
        for ((i, d) in detections.withIndex()) {
            if (cancel()) throw CancelledException()
            progress?.onProgress("Reading face ${i + 1} of ${detections.size}", 0.05f + 0.1f * i / max(1, detections.size))
            // A detector that measures pose itself (MediaPipe) beats the keypoint fallback.
            val detectorPose = d.pose
            val poseResult = if (detectorPose != null && models.pose is KeypointPoseEstimator) PoseResult(detectorPose, null)
            else models.pose.estimate(image, d)
            val embedding = models.embedder.embed(image, d.keypoints)
            val attrs = models.attributes?.estimate(image, d.box, poseResult.pose.roll)
            faces += FaceAnalysis(i, d, poseResult.pose, poseResult.landmarks68, embedding, attrs)
        }
        return PreparedPhoto(image, faces)
    }

    // ---- anonymisation -------------------------------------------------------------

    /**
     * Anonymises [photo] into [output], which must be the same size and should
     * start as a copy of the original. [locked] is a preset's locked identity.
     */
    fun anonymize(
        photo: PreparedPhoto,
        output: PixelImage,
        settings: AnonymizeSettings,
        locked: FloatArray? = null,
        progress: ProgressListener? = null,
        cancel: () -> Boolean = { false },
    ): AnonymizeResult {
        require(output.width == photo.image.width && output.height == photo.image.height)
        val timings = LinkedHashMap<String, Long>()
        val faces = photo.faces
        val primary = faces.maxByOrNull { it.box.area }
        val selected = when (settings.faces) {
            FaceSelection.ALL -> faces
            FaceSelection.LARGEST -> listOfNotNull(primary)
        }.sortedByDescending { it.box.area }

        var lockedTarget = locked?.let { Embeddings.normalised(it) }
        val plans = LinkedHashMap<Int, FacePlan>()
        val layers = LinkedHashMap<Int, FaceLayer>()
        val total = max(1, selected.size)
        val painted = ArrayList<IntRect>()

        for ((n, face) in selected.withIndex()) {
            if (cancel()) throw CancelledException()
            val base = 0.15f + 0.6f * n / total
            progress?.onProgress("Replacing face ${n + 1} of ${selected.size}", base)
            val t0 = System.nanoTime()
            val plan = if (settings.identityMode == IdentityMode.SAME_FAKE) {
                val fixed = lockedTarget
                if (fixed != null) {
                    FacePlan(face, fixed, -1, settings.difference, locked = true)
                } else {
                    // No preset yet: derive the locked identity from the main face.
                    choosePlan(photo, face, settings, cancel).also { lockedTarget = it.target }.copy(locked = true)
                }
            } else {
                choosePlan(photo, face, settings, cancel)
            }
            plans[face.index] = plan
            layers[face.index] = buildLayer(photo, plan, settings, level = 0)
            timings["face${face.index}"] = (System.nanoTime() - t0) / 1_000_000
        }

        // Paint, verify, escalate.
        progress?.onProgress("Checking", 0.8f)
        repaint(photo.image, output, layers.values, settings, painted)
        val outcomes = LinkedHashMap<Int, FaceOutcome>()
        for (face in selected) {
            if (cancel()) throw CancelledException()
            var plan = plans.getValue(face.index)
            var check = models.verifier.verify(output, face)
            var attempts = 1
            var level = 0
            while (check.similarity >= config.targetSimilarity && level < config.maxEscalations) {
                level++
                attempts++
                progress?.onProgress("Face ${face.index + 1} still resembles the original, changing it more", 0.85f)
                plan = escalate(plan, level)
                layers[face.index] = buildLayer(photo, plan, settings, level)
                repaint(photo.image, output, layers.values, settings, painted)
                check = models.verifier.verify(output, face)
            }
            var blurred = false
            if (check.similarity >= config.passThreshold) {
                layers[face.index] = blurLayer(photo, face, settings)
                repaint(photo.image, output, layers.values, settings, painted)
                check = models.verifier.verify(output, face)
                blurred = true
            }
            outcomes[face.index] = FaceOutcome(
                index = face.index, box = face.box, pose = face.pose,
                renderer = if (blurred) "blur" else models.renderers.choose(face).id,
                similarity = check.similarity, redetected = check.redetected, attempts = attempts, blurred = blurred,
                original = face.attributes, rendered = plan.renderedAttributes,
                candidate = plan.candidate, thetaDeg = plan.thetaDeg, target = plan.target,
            )
        }
        // Painting a later face can touch an earlier one; re-check everything once at the end.
        progress?.onProgress("Final check", 0.95f)
        for (face in selected) {
            val o = outcomes.getValue(face.index)
            if (o.blurred) continue
            val check = models.verifier.verify(output, face)
            if (check.similarity >= config.passThreshold) {
                layers[face.index] = blurLayer(photo, face, settings)
                repaint(photo.image, output, layers.values, settings, painted)
                val after = models.verifier.verify(output, face)
                outcomes[face.index] = o.copy(blurred = true, renderer = "blur", similarity = after.similarity, redetected = after.redetected)
            } else {
                outcomes[face.index] = o.copy(similarity = check.similarity, redetected = check.redetected)
            }
        }
        val skipped = faces.filter { it.index !in outcomes }.map {
            FaceOutcome(it.index, it.box, it.pose, "none", 1f, true, 0, false, it.attributes, null, -1, 0f, it.embedding, skipped = true)
        }
        progress?.onProgress("Done", 1f)
        val lockOut = lockedTarget ?: primary?.let { p -> plans[p.index]?.target }
        return AnonymizeResult((outcomes.values + skipped).sortedBy { it.index }, lockOut, primary?.index, timings)
    }

    /** Convenience for one-off use: prepare, copy, anonymise. */
    fun process(image: PixelImage, settings: AnonymizeSettings, locked: FloatArray? = null): Pair<IntArrayImage, AnonymizeResult> {
        val photo = prepare(image)
        val out = IntArrayImage.copyOf(image)
        return out to anonymize(photo, out, settings, locked)
    }

    // ---- planning -----------------------------------------------------------------

    internal data class FacePlan(
        val face: FaceAnalysis,
        val target: FloatArray,
        val candidate: Int,
        val thetaDeg: Float,
        val locked: Boolean = false,
        val renderedAttributes: Attributes? = null,
        val seed: Long = 0,
    )

    /**
     * Picks the new identity for one face. Seeded candidates are tried in
     * order; the first that keeps the face's facial hair (or lack of it) and,
     * with "Keep gender & age" on, reads as the same gender within the age
     * tolerance wins. If none does, the closest one is used. Deterministic for
     * a given seed. Facial hair is judged on the renderer's raw output, so
     * candidates that fail it cost one small inference, not a restore.
     */
    private fun choosePlan(photo: PreparedPhoto, face: FaceAnalysis, settings: AnonymizeSettings, cancel: () -> Boolean): FacePlan {
        val theta = settings.difference
        val seed = settings.seed
        val attrsModel = models.attributes
        val orig = face.attributes
        val checkAttributes = settings.keepGenderAge && attrsModel != null && orig != null
        var best: FacePlan? = null
        var bestScore = Float.MAX_VALUE
        for (k in 0 until config.candidates) {
            if (cancel()) throw CancelledException()
            val target = IdentityMixer.target(face.embedding, seed, k, theta)
            val plan = FacePlan(face, target, k, theta, seed = seed)
            val hair = facialHairCost(photo, plan)
            val hairOk = hair <= FacialHair.TOLERANCE
            if (!checkAttributes) {
                if (hairOk) return plan
                if (hair < bestScore) { bestScore = hair; best = plan }
                continue
            }
            if (!hairOk) {
                // Only a fallback: judged on facial hair alone, behind any candidate that was fully checked.
                val score = 1000f + hair
                if (score < bestScore) { bestScore = score; best = plan }
                continue
            }
            val layer = buildLayer(photo, plan, settings, level = 0)
            val got = attributesOf(photo.image, face, layer)
            val sameGender = got.gender == orig!!.gender
            val ageGap = abs(got.age - orig.age)
            val withAttrs = plan.copy(renderedAttributes = got)
            if (sameGender && ageGap <= config.ageTolerance) return withAttrs
            val score = ageGap + (if (sameGender) 0f else 100f) + hair * 10f
            if (score < bestScore) {
                bestScore = score
                best = withAttrs
            }
        }
        val chosen = best!!
        if (checkAttributes && chosen.renderedAttributes == null) {
            return chosen.copy(renderedAttributes = attributesOf(photo.image, face, buildLayer(photo, chosen, settings, level = 0)))
        }
        return chosen
    }

    /** How much a candidate changes the face's facial hair, from the renderer's raw output (0 when it cannot tell). */
    private fun facialHairCost(photo: PreparedPhoto, plan: FacePlan): Float {
        val rendered = render(photo, plan)
        val before = rendered.alignedBefore ?: return 0f
        val after = rendered.alignedAfter ?: return 0f
        return FacialHair.cost(before, after)
    }

    private fun render(photo: PreparedPhoto, plan: FacePlan, level: Int = 0): RenderedFace {
        val renderer = models.renderers.choose(plan.face)
        return photo.renders.getOrPut(renderKey(plan, level)) {
            renderer.render(RenderRequest(photo.image, plan.face, plan.target, level, plan.seed))
        }
    }

    private fun renderKey(plan: FacePlan, level: Int) =
        key(plan.face, plan.target) + ":" + models.renderers.choose(plan.face).id + ":" + level

    /** A bigger change for a face that still resembles the original. */
    private fun escalate(plan: FacePlan, level: Int): FacePlan {
        val e = plan.face.embedding
        return if (plan.locked) {
            // Keep as much of the locked identity as possible, just further from this face.
            val maxCos = if (level == 1) 0.10f else -0.15f
            val pushed = IdentityMixer.pushAway(plan.target, e, maxCos)
            plan.copy(target = pushed, thetaDeg = IdentityMixer.angleDeg(pushed, e))
        } else {
            val theta = if (level == 1) (max(plan.thetaDeg, 60f) + 25f).coerceAtMost(115f) else 140f
            val dir = IdentityMixer.direction(e, plan.seed, max(0, plan.candidate))
            plan.copy(target = IdentityMixer.rotateAway(e, dir, theta), thetaDeg = theta)
        }
    }

    // ---- rendering ----------------------------------------------------------------

    private fun key(face: FaceAnalysis, target: FloatArray) = "${face.index}:${target.contentHashCode()}"

    /** Render, restore, colour-match and mask one face into a paintable layer. */
    private fun buildLayer(photo: PreparedPhoto, plan: FacePlan, settings: AnonymizeSettings, level: Int): FaceLayer {
        val face = plan.face
        val r = settings.realism
        val rk = renderKey(plan, level)
        val rendered = render(photo, plan, level)
        // Escalation leans on the restorer: lower fidelity invents more of its own detail.
        val fidelity = (r.fidelity - 0.25f * level).coerceIn(0f, 1f)
        val strength = if (level > 0) max(r.restoreStrength, 0.85f) else r.restoreStrength
        val restorer = models.restorers[r.restorer]
        val restored = if (restorer != null && rendered.needsRestore && rendered.space.aligned && strength > 0f) {
            val raw = photo.restores.getOrPut("$rk:${r.restorer}:$fidelity") { restorer.restore(rendered.image, fidelity) }
            rendered.image.copy().mixWith(raw, strength)
        } else rendered.image
        val original = rendered.space.read(photo.image)
        val maskCfg = r.maskConfig(extraGrow = 0.25f * level)
        val mask = photo.masks.getOrPut("${face.index}:${rendered.space.aligned}:$maskCfg") {
            models.masker.build(original, coverage = FloatImage.mask(original.width, original.height, 1f), maskCfg, rendered.space.aligned)
        }
        val alpha = mask.alpha.copy()
        for (i in alpha.data.indices) alpha.data[i] = minOf(alpha.data[i], rendered.coverage.data[i])
        val coloured = Compositor.colourMatch(restored, original, mask.skin, r.skinToneMatch)
        return FaceLayer(rendered.space, coloured, alpha, LayerKind.RENDERED, layerSeed(plan, face), face.box.area)
    }

    private fun blurLayer(photo: PreparedPhoto, face: FaceAnalysis, settings: AnonymizeSettings): FaceLayer {
        val space = WorkSpace.boxCentred(face, WorkSpace.SIZE, margin = 1.5)
        return Compositor.blurLayer(space.read(photo.image), space, settings.seed xor face.index.toLong(), face.box.area)
    }

    private fun layerSeed(plan: FacePlan, face: FaceAnalysis) = plan.seed * 31 + face.index

    /**
     * Puts the original back wherever an earlier paint touched, then paints
     * [layers]. Only face regions are ever copied, so this stays cheap on very
     * large photos and keeps an [com.pikasso.core.image.OverlayImage] output small.
     */
    private fun repaint(
        original: PixelImage, output: PixelImage, layers: Collection<FaceLayer>,
        settings: AnonymizeSettings, painted: MutableList<IntRect>,
    ) {
        if (original !== output) for (r in painted) copyRegion(original, output, r)
        painted.clear()
        for (l in layers) l.bounds(output.width, output.height).takeIf { !it.isEmpty }?.let { painted += it }
        Compositor.paint(original, output, layers.toList(), settings.realism.grain)
    }

    /** Gender and age as the genderage model sees the face with [layer] painted in. */
    private fun attributesOf(image: PixelImage, face: FaceAnalysis, layer: FaceLayer): Attributes {
        val est = models.attributes!!
        val crop = est.cropFor(face.box, face.pose.roll)
        return est.estimateCrop(previewThrough(image, layer, crop, est.cropSize, est.residualShrink))
    }

    companion object {
        /**
         * The photo seen through [crop] (photo to crop pixels) with [layer]
         * blended in, filtered exactly like a crop of the finished photo would be,
         * so before and after are measured the same way.
         */
        fun previewThrough(image: PixelImage, layer: FaceLayer, crop: Affine, size: Int, residualShrink: Double = 1.0): FloatImage {
            val view = ImageOps.warpFromPixels(image, crop, size, size, Border.CONSTANT, maxResidualShrink = residualShrink)
            val workToCrop = crop.after(layer.space.toImage)
            val rgb = ImageOps.warpShrinking(layer.rgb, workToCrop, size, size, Border.REPLICATE, maxResidualShrink = residualShrink)
            val a = ImageOps.warpShrinking(layer.alpha, workToCrop, size, size, Border.CONSTANT, maxResidualShrink = residualShrink)
            return view.blendFrom(rgb, a)
        }

        fun copyRegion(src: PixelImage, dst: PixelImage, r: IntRect) {
            val rect = r.intersect(IntRect(0, 0, src.width, src.height))
            if (rect.isEmpty) return
            val rows = max(1, (1 shl 20) / rect.width)
            val buf = IntArray(rect.width * rows)
            var y = rect.y
            while (y < rect.y2) {
                val h = minOf(rows, rect.y2 - y)
                src.getPixels(buf, 0, rect.width, rect.x, y, rect.width, h)
                dst.setPixels(buf, 0, rect.width, rect.x, y, rect.width, h)
                y += h
            }
        }

        fun copyPixels(src: PixelImage, dst: PixelImage) {
            if (src === dst) return
            val rows = max(1, (1 shl 20) / src.width)
            val buf = IntArray(src.width * rows)
            var y = 0
            while (y < src.height) {
                val h = minOf(rows, src.height - y)
                src.getPixels(buf, 0, src.width, 0, y, src.width, h)
                dst.setPixels(buf, 0, src.width, 0, y, src.width, h)
                y += h
            }
        }

        /** Square crop of [image] around a face, for preset thumbnails and results grids. */
        fun faceThumbnail(image: PixelImage, face: FaceAnalysis, size: Int = 256): FloatImage {
            val b = face.box
            val m = Affine.centreCrop(b.cx.toDouble(), b.cy.toDouble(), size, size / (max(b.width, b.height) * 1.7), -face.pose.roll.toDouble())
            return ImageOps.warpFromPixels(image, m, size, size, Border.REPLICATE)
        }
    }
}
