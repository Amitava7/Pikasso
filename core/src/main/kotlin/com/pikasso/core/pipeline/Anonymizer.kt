package com.pikasso.core.pipeline

import com.pikasso.core.Diagnostics
import com.pikasso.core.composite.Compositor
import com.pikasso.core.composite.FaceLayer
import com.pikasso.core.composite.FaceMask
import com.pikasso.core.composite.FaceMasker
import com.pikasso.core.composite.LayerKind
import com.pikasso.core.composite.SkinTexture
import com.pikasso.core.composite.MaskConfig
import com.pikasso.core.detect.DetectOptions
import com.pikasso.core.detect.FaceDetector
import com.pikasso.core.face.Attributes
import com.pikasso.core.face.FaceAnalysis
import com.pikasso.core.face.Gender
import com.pikasso.core.face.HeadPose
import com.pikasso.core.geometry.Affine
import com.pikasso.core.geometry.Box
import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.identity.AttributeEstimator
import com.pikasso.core.identity.DonorBank
import com.pikasso.core.identity.DonorDirections
import com.pikasso.core.identity.Embeddings
import com.pikasso.core.identity.FaceEmbedder
import com.pikasso.core.identity.FacialHair
import com.pikasso.core.identity.IdentityMixer
import com.pikasso.core.identity.SkinTone
import com.pikasso.core.identity.Traits
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.IntArrayImage
import com.pikasso.core.image.IntRect
import com.pikasso.core.image.OverlayImage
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
import kotlin.math.min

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
    /** Synthetic people new identities are rotated toward; without them, seeded random directions. */
    val donors: DonorBank? = null,
    /** Redraws fine detail on a chosen, already restored face; may work larger than the work space. */
    val detailer: FaceRestorer? = null,
)

data class PipelineConfig(
    val detect: DetectOptions = DetectOptions(),
    /** A face passes when its similarity to the original is below this. */
    val passThreshold: Float = 0.30f,
    /**
     * The search aims for "not matched": the first candidate below this that
     * keeps every trait wins. Failing that, the best candidate below
     * [passThreshold] that keeps them is used.
     */
    val targetSimilarity: Float = 0.25f,
    /** Rounds of candidates after the first, each a few degrees further from the original, before falling back to blur. */
    val maxEscalations: Int = 2,
    /** Degrees added to "How different" per round. */
    val escalationStepDeg: Float = 6f,
    val maxThetaDeg: Float = 96f,
    /** Seeded candidates rendered per round. */
    val candidates: Int = 6,
    /** "Keep age": the new face's age may differ by at most this many years. */
    val ageTolerance: Float = 6f,
    /** How surely, beyond even odds, the new face must read as the original's gender. */
    val genderMargin: Float = 0.15f,
    /** Last resort for a thick beard: bearded donors drawing a beard of their own (a big change). */
    val drawnBeardFallback: Boolean = true,
    /** Facial-hair change allowed when the original beard was put back (the beard is the original's). */
    val beardToleranceRestored: Float = FacialHair.TOLERANCE_RESTORED,
    /**
     * Rotate bearded faces toward bearded donors. The original's beard is put
     * back over the new face either way; a clean-shaven donor keeps the swap
     * from painting stubble shadows of its own around it.
     */
    val beardedDonors: Boolean = false,
)

/**
 * The thresholds for a change level. Strong is the brief's bar (face
 * recognition no longer matches); Light accepts faces that only look a
 * little different, which face recognition will usually still match.
 */
fun PipelineConfig.forLevel(level: ChangeLevel): PipelineConfig = when (level) {
    ChangeLevel.STRONG -> this
    ChangeLevel.MEDIUM -> copy(targetSimilarity = 0.38f, passThreshold = 0.45f)
    ChangeLevel.LIGHT -> copy(
        targetSimilarity = 0.68f, passThreshold = 0.80f, drawnBeardFallback = false, beardToleranceRestored = 1.0f,
    )
}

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
    /** Candidates rendered: 1 means the first one passed. */
    val attempts: Int,
    /** True when no render passed and the face was blurred instead. */
    val blurred: Boolean,
    val original: Attributes?,
    /** Gender and age of the finished face, as the classifier reads it. */
    val rendered: Attributes?,
    val candidate: Int,
    val thetaDeg: Float,
    val target: FloatArray,
    val skipped: Boolean = false,
    /** What the face had to keep. */
    val traits: Traits? = null,
    /** True when the original's beard was put back over the new face. */
    val beardRestored: Boolean = false,
    /** Facial-hair change from the original to the finished face (0 = the same); null where it cannot be measured. */
    val beardChange: Float? = null,
    /** Why a face was blurred: it still resembled the original, or no new face kept its gender. */
    val blurReason: BlurReason? = null,
) {
    val verdict get() = Verdict.of(similarity)
    val flagged get() = blurred

    /**
     * Whether the finished face reads as the original's gender (null when
     * blurred, skipped or unknown); for an original the classifier was unsure
     * about, whether it reads about as unsure.
     */
    val genderKept: Boolean?
        get() = if (blurred || skipped) null else rendered?.let { r ->
            traits?.let { t ->
                if (t.genderCertain) (r.gender == Gender.MALE) == t.male
                else abs(r.maleProbability - t.maleProbability) <= Anonymizer.UNSURE_GENDER_DRIFT + 0.05f
            }
        }
}

enum class BlurReason { RESEMBLES_ORIGINAL, GENDER }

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
    internal val info = LruCache<Int, FaceInfo>(64)
}

/** What the pipeline reads off one original face before replacing it. */
internal class FaceInfo(
    val traits: Traits,
    val space: WorkSpace,
    val labels: ByteArray?,
    /** The five landmarks in [space] pixels. */
    val keypoints: FloatArray,
    /** Pixels whose colour says nothing about the skin tone: beard and glasses frames. */
    val notSkin: FloatImage?,
    /** Where the original's facial hair is, when it has a beard. */
    val beard: FacialHair.Analysis?,
    /** The original aligned to the ArcFace 128 layout, for facial-hair comparisons (null for profiles). */
    val aligned128: FloatImage?,
)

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
 * restore, composite, verify, and blur whatever still fails.
 *
 * Each face keeps its gender, beard and glasses (and, with "Keep age", its
 * age bracket). New identities are rotated toward synthetic people who share
 * those traits, and every candidate is checked on the finished, composited
 * face before it is accepted: gender and age by the classifier, beard by
 * comparing the moustache and chin with the original, and similarity to the
 * original by ArcFace. The original's glasses frames and, where a swap
 * paints over it, its beard are put back over the new face.
 */
class Anonymizer(val models: PipelineModels, val config: PipelineConfig = PipelineConfig()) {

    private val donorDirections = models.donors?.takeIf { it.size > 0 }?.let { DonorDirections(it) }

    /** The thresholds for the photo being processed: [config] adjusted to its change level. */
    @Volatile private var cfg: PipelineConfig = config

    // ---- analysis ----------------------------------------------------------------

    fun prepare(image: PixelImage, progress: ProgressListener? = null, cancel: () -> Boolean = { false }): PreparedPhoto {
        progress?.onProgress("Finding faces", 0.02f)
        Diagnostics.log { "photo ${image.width}x${image.height}: finding faces" }
        val detections = Diagnostics.timed("face detection") { models.detector.detect(image, config.detect) }
        Diagnostics.log { "found ${detections.size} face(s)" + detections.joinToString("") { "\n  ${it.source} box ${it.box} score %.2f".format(it.score) } }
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
            Diagnostics.log {
                "face $i: ${poseResult.pose}, " + (attrs?.let { "male %.2f, age %.0f".format(it.maleProbability, it.age) } ?: "no gender/age model")
            }
        }
        return PreparedPhoto(image, faces)
    }

    /** What [face] has to keep: gender, beard, glasses, age. */
    fun traitsOf(photo: PreparedPhoto, face: FaceAnalysis): Traits = info(photo, face).traits

    private fun info(photo: PreparedPhoto, face: FaceAnalysis): FaceInfo = photo.info.getOrPut(face.index) {
        val space = models.renderers.choose(face).workSpace(face)
        val crop = space.read(photo.image)
        val mask = models.masker.build(crop, FloatImage.mask(crop.width, crop.height, 1f), MaskConfig(), space.aligned, eyesIn(space, face))
        val kps = keypointsIn(space, face)
        val beard = mask.labels?.let { FacialHair.analyse(crop, it, kps) }
        val maleProbability = face.attributes?.maleProbability
        val beardKept = beard?.takeIf { Traits.of(maleProbability, null, it, false).beard }
        val notSkin = listOfNotNull(beardKept?.mask, mask.frames).takeIf { it.isNotEmpty() }?.let { masks ->
            FloatImage(crop.width, crop.height, 1, FloatArray(crop.plane) { i -> masks.maxOf { it.data[i] } })
        }
        val skin = mask.labels?.let { SkinTone.measure(crop, it, kps, notSkin) }
        val traits = Traits.of(maleProbability, face.attributes?.age, beard, mask.glasses, skin)
        Diagnostics.log {
            "face ${face.index} keeps: ${if (traits.male) "man" else "woman"}${if (traits.genderCertain) "" else " (unsure)"}, " +
                "beard ${traits.beard} (score ${beard?.score?.let { "%.2f".format(it) } ?: "-"}), glasses ${traits.glasses}, " +
                "skin ${skin?.joinToString("/") { "%.0f".format(it) } ?: "-"}, renderer ${models.renderers.choose(face).id}"
        }
        val aligned = if (space.aligned) aligned128(photo.image, face) else null
        FaceInfo(traits, space, mask.labels, kps, notSkin, beard?.takeIf { traits.beard }, aligned)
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
        /** With [FaceSelection.MINE]: the owner's face (its original ArcFace embedding). */
        owner: FloatArray? = null,
    ): AnonymizeResult {
        require(output.width == photo.image.width && output.height == photo.image.height)
        cfg = config.forLevel(settings.change)
        Diagnostics.log { "change level ${settings.change}: aim below %.2f, blur at %.2f".format(cfg.targetSimilarity, cfg.passThreshold) }
        val timings = LinkedHashMap<String, Long>()
        val faces = photo.faces
        val primary = faces.maxByOrNull { it.box.area }
        val selected = when (settings.faces) {
            FaceSelection.ALL -> faces
            FaceSelection.LARGEST -> listOfNotNull(primary)
            FaceSelection.MINE -> if (owner == null) listOfNotNull(primary) else faces.filter { f ->
                val sim = Embeddings.dot(Embeddings.normalised(owner), f.embedding)
                Diagnostics.log { "face ${f.index}: %.2f like the owner's face".format(sim) }
                sim >= OWNER_MATCH
            }
        }.sortedByDescending { it.box.area }

        var lockedTarget = locked?.let { Embeddings.normalised(it) }
        val chosen = LinkedHashMap<Int, Evaluated>()
        val layers = LinkedHashMap<Int, FaceLayer>()
        val total = max(1, selected.size)
        val painted = ArrayList<IntRect>()
        // Donors other faces in this photo already use: nobody gets a twin.
        val used = HashSet<Int>()

        if (settings.identityMode == IdentityMode.SAME_FAKE && lockedTarget == null && selected.isNotEmpty()) {
            progress?.onProgress("Creating the fake person", 0.1f)
            lockedTarget = bootstrapIdentity(photo, selected.first(), settings, cancel)
        }

        for ((n, face) in selected.withIndex()) {
            if (cancel()) throw CancelledException()
            reporter = Reporter(progress, "Face ${n + 1} of ${selected.size}", 0.15f + 0.6f * n / total, 0.15f + 0.6f * (n + 1) / total)
            reporter?.step("reading the face", 0f)
            Diagnostics.log { "face ${face.index}: replacing (${n + 1} of ${selected.size})" }
            val t0 = System.nanoTime()
            val fixed = lockedTarget
            val picked = if (settings.ownLook) fixed ?: pickedTarget(face, settings) else null
            val ev = if (picked != null) {
                ownLookPlan(photo, face, picked, settings)
            } else if (settings.identityMode == IdentityMode.SAME_FAKE && fixed != null) {
                lockedPlan(photo, face, fixed, settings, cancel, used)
            } else {
                choosePlan(photo, face, settings, cancel, used)
            }
            used += ev.plan.donors
            chosen[face.index] = ev
            detailed(photo, ev, settings)?.let { layers[face.index] = it }
            timings["face${face.index}"] = (System.nanoTime() - t0) / 1_000_000
            Diagnostics.log {
                "face ${face.index}: chose candidate ${ev.plan.candidate} after ${ev.tries} tries in ${timings["face${face.index}"]} ms " +
                    "(similarity %.3f, keeps traits ${ev.keepsTraits})".format(ev.similarity)
            }
        }
        reporter = null

        // Paint, verify, search further where the finished photo disagrees with the preview.
        progress?.onProgress("Checking", 0.8f)
        repaint(photo.image, output, layers.values, settings, painted)
        val outcomes = LinkedHashMap<Int, FaceOutcome>()
        for (face in selected) {
            if (cancel()) throw CancelledException()
            var ev = chosen.getValue(face.index)
            var check = models.verifier.verify(output, face)
            var attempts = ev.tries
            Diagnostics.log { "face ${face.index}: verified similarity %.3f, found again ${check.redetected}".format(check.similarity) }
            while (ev.layer != null && check.similarity >= cfg.targetSimilarity && ev.searched < cfg.maxEscalations) {
                progress?.onProgress("Face ${face.index + 1} still resembles the original, changing it more", 0.85f)
                reporter = Reporter(progress, "Face ${face.index + 1}, changing it more", 0.82f, 0.9f)
                ev = choosePlan(photo, face, settings, cancel, used, fromRound = ev.searched + 1)
                attempts += ev.tries
                used += ev.plan.donors
                val layer = detailed(photo, ev, settings)
                if (layer != null) layers[face.index] = layer else layers.remove(face.index)
                repaint(photo.image, output, layers.values, settings, painted)
                check = models.verifier.verify(output, face)
            }
            reporter = null
            chosen[face.index] = ev
            val reason = when {
                // The owner chose this face: it is shown with its score, never blurred.
                ev.approved -> null
                ev.layer == null || !ev.genderOk -> BlurReason.GENDER
                check.similarity >= cfg.passThreshold -> BlurReason.RESEMBLES_ORIGINAL
                else -> null
            }
            if (reason != null) {
                Diagnostics.log { "face ${face.index}: blurred ($reason)" }
                layers[face.index] = blurLayer(photo, face, settings)
                repaint(photo.image, output, layers.values, settings, painted)
                check = models.verifier.verify(output, face)
            }
            outcomes[face.index] = FaceOutcome(
                index = face.index, box = face.box, pose = face.pose,
                renderer = if (reason != null) "blur" else models.renderers.choose(face).id,
                similarity = check.similarity, redetected = check.redetected, attempts = attempts, blurred = reason != null,
                original = face.attributes, rendered = null,
                candidate = ev.plan.candidate, thetaDeg = ev.plan.thetaDeg, target = ev.plan.target,
                traits = info(photo, face).traits, beardRestored = reason == null && ev.beardRestored, blurReason = reason,
            )
        }
        // Painting a later face can touch an earlier one; re-check everything once at the end.
        progress?.onProgress("Final check", 0.95f)
        for (face in selected) {
            val o = outcomes.getValue(face.index)
            if (o.blurred || chosen.getValue(face.index).approved) continue
            val check = models.verifier.verify(output, face)
            if (check.similarity >= cfg.passThreshold) {
                layers[face.index] = blurLayer(photo, face, settings)
                repaint(photo.image, output, layers.values, settings, painted)
                val after = models.verifier.verify(output, face)
                outcomes[face.index] = o.copy(
                    blurred = true, renderer = "blur", similarity = after.similarity, redetected = after.redetected,
                    beardRestored = false, blurReason = BlurReason.RESEMBLES_ORIGINAL,
                )
            } else {
                outcomes[face.index] = o.copy(similarity = check.similarity, redetected = check.redetected)
            }
        }
        // What the finished faces kept, measured on the output itself.
        for (face in selected) {
            val o = outcomes.getValue(face.index)
            if (o.blurred) continue
            val after = models.attributes?.estimate(output, face.box, face.pose.roll)
            val before = info(photo, face).aligned128
            val change = before?.let { FacialHair.cost(it, aligned128(output, face)) }
            outcomes[face.index] = o.copy(rendered = after, beardChange = change)
        }
        val skipped = faces.filter { it.index !in outcomes }.map {
            FaceOutcome(it.index, it.box, it.pose, "none", 1f, true, 0, false, it.attributes, null, -1, 0f, it.embedding, skipped = true)
        }
        progress?.onProgress("Done", 1f)
        val lockOut = lockedTarget ?: primary?.let { p -> chosen[p.index]?.plan?.target }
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
        val seed: Long = 0,
        /** Search round (0 first); also the renderer's escalation level. */
        val round: Int = 0,
        /** Synthetic donors the target was rotated toward. */
        val donors: List<Int> = emptyList(),
        /**
         * Put the original's own beard back over the new face. False for the
         * last-resort round: a bearded donor draws a beard of its own, because a
         * big beard kept pixel for pixel keeps the face recognisable.
         */
        val ownBeard: Boolean = true,
    )

    /** One candidate, rendered and measured on the composited face. */
    internal class Evaluated(
        val plan: FacePlan,
        /** Null when the candidate was rejected before its layer was finished. */
        val layer: FaceLayer?,
        val attributes: Attributes?,
        val similarity: Float,
        val beardChange: Float?,
        val genderOk: Boolean,
        val ageOk: Boolean,
        val beardOk: Boolean,
        val beardRestored: Boolean,
        /** The new face's skin tone, before colour matching, is close to the original's. */
        val skinOk: Boolean = true,
        /** Candidates the search rendered up to and including this one. */
        var tries: Int = 1,
        /** The last round the search that chose this candidate went through. */
        var searched: Int = plan.round,
        /** The owner's own pick, used whatever the checks say. */
        val approved: Boolean = false,
    ) {
        val keepsTraits get() = layer != null && genderOk && ageOk && beardOk && skinOk

        fun accepted(target: Float) = keepsTraits && similarity < target

        /** For when nothing is accepted: gender first, then passing at all, then skin tone, beard, age and similarity. */
        fun betterThan(o: Evaluated, pass: Float): Boolean {
            fun rank(e: Evaluated) = listOf(e.layer != null && e.genderOk, e.similarity < pass, e.skinOk, e.beardOk, e.ageOk)
            val a = rank(this)
            val b = rank(o)
            for (i in a.indices) if (a[i] != b[i]) return a[i]
            return similarity < o.similarity
        }
    }

    /**
     * Picks the new identity for one face. Each round renders seeded
     * candidates at "How different" plus a few degrees per round, toward the
     * face's nearest synthetic donors, and judges each on the composited
     * face: the first that keeps gender, beard and (with "Keep age") age and
     * reaches the target similarity wins. Failing that, the best candidate
     * that keeps the traits and passes at all ends the search after its
     * round; failing that too, the best candidate is returned and the caller
     * blurs it. Deterministic for a given seed.
     */
    private fun choosePlan(
        photo: PreparedPhoto, face: FaceAnalysis, settings: AnonymizeSettings, cancel: () -> Boolean,
        used: Set<Int>, fromRound: Int = 0,
    ): Evaluated {
        val traits = info(photo, face).traits
        val renderer = models.renderers.choose(face)
        val perRound = minOf(cfg.candidates, renderer.maxCandidates).coerceAtLeast(1)
        var best: Evaluated? = null
        var tries = 0
        for (round in fromRound..cfg.maxEscalations) {
            val theta = min(settings.difference + round * cfg.escalationStepDeg, cfg.maxThetaDeg)
            for (j in 0 until perRound) {
                if (cancel()) throw CancelledException()
                // Later rounds slide on through the donors as well as turning further.
                val k = round * ((perRound + 1) / 2) + j
                reporter?.candidate(tries, perRound * (cfg.maxEscalations + 1 - fromRound), round)
                val ev = evaluate(photo, candidatePlan(face, traits, settings.seed, k, theta, used, round), settings, traits)
                tries++
                if (ev.accepted(cfg.targetSimilarity)) return ev.also { it.tries = tries; it.searched = round }
                if (best == null || ev.betterThan(best, cfg.passThreshold)) best = ev
            }
            val b = best
            if (b != null && b.keepsTraits && b.similarity < cfg.passThreshold) return b.also { it.tries = tries; it.searched = round }
            // Each round lowers the similarity a few hundredths at most: a face still far above
            // the threshold (typically small and blurry, where ArcFace finds everyone alike) will
            // be blurred anyway, so the remaining rounds are skipped.
            if (b != null && b.similarity > cfg.passThreshold + HOPELESS_PER_ROUND * (cfg.maxEscalations - round)) break
        }
        // A thick beard put back pixel for pixel can keep the whole face recognisable. Last
        // round: bearded donors at the largest change, keeping the beard the swap draws.
        if (cfg.drawnBeardFallback && traits.beard && renderer.workSpace(face).aligned && fromRound <= cfg.maxEscalations) {
            Diagnostics.log { "face ${face.index}: no candidate passes with the original beard; trying drawn beards" }
            for (j in 0 until perRound) {
                if (cancel()) throw CancelledException()
                reporter?.candidate(tries, tries + perRound - j, cfg.maxEscalations + 1)
                reporter?.sub("with a new beard")
                val dir = donorDirections?.direction(face.embedding, true, true, settings.seed, j, used, traits.skin, traits.age)
                val theta = cfg.maxThetaDeg
                val target = dir?.let { IdentityMixer.rotateAway(face.embedding, it.vector, theta) } ?: IdentityMixer.target(face.embedding, settings.seed, 50 + j, theta)
                val plan = FacePlan(face, target, 100 + j, theta, seed = settings.seed, round = cfg.maxEscalations, donors = dir?.donorIds.orEmpty(), ownBeard = false)
                val ev = evaluate(photo, plan, settings, traits)
                tries++
                if (ev.accepted(cfg.targetSimilarity)) return ev.also { it.tries = tries; it.searched = cfg.maxEscalations }
                if (best == null || ev.betterThan(best, cfg.passThreshold)) best = ev
            }
        }
        return best!!.also { it.tries = tries; it.searched = cfg.maxEscalations }
    }

    private fun candidatePlan(face: FaceAnalysis, traits: Traits, seed: Long, k: Int, theta: Float, used: Set<Int>, round: Int): FacePlan {
        // An unsure gender call tries donors of both genders in turn; the gender check then keeps
        // only new faces that read as unsure as the original did.
        val male = if (traits.genderCertain || k % 2 == 0) traits.male else !traits.male
        val dir = donorDirections?.direction(
            face.embedding, male, traits.beard && cfg.beardedDonors && male == traits.male, seed, k, used, traits.skin, traits.age,
        )
        return if (dir != null) {
            FacePlan(face, IdentityMixer.rotateAway(face.embedding, dir.vector, theta), k, theta, seed = seed, round = round, donors = dir.donorIds)
        } else {
            FacePlan(face, IdentityMixer.target(face.embedding, seed, k, theta), k, theta, seed = seed, round = round)
        }
    }

    /**
     * "Same fake person in every photo": the locked identity, pushed a little
     * further from this face if it resembles it. A face of the other gender
     * than the fake (or one the fake cannot be made unrecognisable on) gets a
     * fake of its own instead: gender is never changed.
     */
    private fun lockedPlan(
        photo: PreparedPhoto, face: FaceAnalysis, locked: FloatArray, settings: AnonymizeSettings,
        cancel: () -> Boolean, used: Set<Int>,
    ): Evaluated {
        val traits = info(photo, face).traits
        var best: Evaluated? = null
        var tries = 0
        for ((round, maxCos) in listOf<Float?>(null, 0.10f, -0.15f).withIndex()) {
            if (cancel()) throw CancelledException()
            val target = if (maxCos == null) locked else IdentityMixer.pushAway(locked, face.embedding, maxCos)
            val plan = FacePlan(face, target, -1, IdentityMixer.angleDeg(target, face.embedding), locked = true, seed = settings.seed, round = round)
            reporter?.candidate(tries, 3, round)
            val ev = evaluate(photo, plan, settings, traits)
            tries++
            if (!ev.genderOk) break
            if (ev.accepted(cfg.targetSimilarity)) return ev.also { it.tries = tries; it.searched = cfg.maxEscalations }
            if (best == null || ev.betterThan(best, cfg.passThreshold)) best = ev
        }
        val b = best
        if (b != null && b.genderOk && b.layer != null && b.similarity < cfg.passThreshold) {
            // Kept as the locked fake: a further search would hand this face an identity of its own.
            return b.also { it.tries = tries; it.searched = cfg.maxEscalations }
        }
        return choosePlan(photo, face, settings, cancel, used).also { it.tries += tries }
    }

    /** The identity [AnonymizeSettings.look] stands for on [face], or null when none is picked. */
    private fun pickedTarget(face: FaceAnalysis, settings: AnonymizeSettings): FloatArray? {
        val look = settings.look ?: return null
        val a = models.donors?.donors?.getOrNull(look.first)?.embedding ?: return null
        val b = models.donors.donors.getOrNull(look.second)?.embedding ?: return null
        val blend = Embeddings.normalised(FloatArray(a.size) { look.weight * a[it] + (1f - look.weight) * b[it] })
        return IdentityMixer.rotateAway(face.embedding, blend, settings.difference)
    }

    /**
     * The owner's own face with the look they picked: rendered once and used.
     * No search and no substitutes, so every photo gets the same face.
     */
    private fun ownLookPlan(photo: PreparedPhoto, face: FaceAnalysis, target: FloatArray, settings: AnonymizeSettings): Evaluated {
        val plan = FacePlan(face, target, -1, IdentityMixer.angleDeg(target, face.embedding), locked = true, seed = settings.seed)
        reporter?.step("drawing your chosen face", 0.1f)
        return evaluate(photo, plan, settings, info(photo, face).traits, approved = true).also { it.searched = cfg.maxEscalations }
    }

    /**
     * The fake person for "same fake person in every photo", made from the
     * main face: its new identity is chosen as usual, rendered, and then
     * *measured*. The swapper reproduces the embedding of a real rendered face
     * far more faithfully than a raw rotated target, so locking the measured
     * identity is what makes the fake look like the same person on every
     * photo and at every angle. It is kept well away from the setup face.
     */
    private fun bootstrapIdentity(photo: PreparedPhoto, face: FaceAnalysis, settings: AnonymizeSettings, cancel: () -> Boolean): FloatArray {
        if (settings.ownLook) pickedTarget(face, settings)?.let { return it }
        val ev = choosePlan(photo, face, settings, cancel, emptySet())
        // A light change is meant to stay close: pushing it away would make it someone else.
        if (settings.change == ChangeLevel.LIGHT) return ev.plan.target
        val layer = ev.layer ?: return ev.plan.target
        val scratch = OverlayImage(photo.image)
        Compositor.paint(photo.image, scratch, listOf(layer), settings.realism.grain)
        val measured = Embeddings.normalised(models.embedder.embed(scratch, face.keypoints))
        return if (Embeddings.dot(measured, face.embedding) > BOOTSTRAP_MAX_COS) {
            IdentityMixer.pushAway(measured, face.embedding, BOOTSTRAP_MAX_COS)
        } else measured
    }

    /**
     * Renders [plan] and measures it on the composited face. A swap whose raw
     * output already reads as the wrong gender is rejected before the
     * (expensive) restore.
     */
    private fun evaluate(photo: PreparedPhoto, plan: FacePlan, settings: AnonymizeSettings, traits: Traits, approved: Boolean = false): Evaluated {
        val face = plan.face
        val t0 = System.nanoTime()
        reporter?.sub("drawing the new face")
        val rendered = render(photo, plan, plan.round, traits)
        val tRender = (System.nanoTime() - t0) / 1_000_000
        if (!approved && models.attributes != null && rendered.needsRestore) {
            val raw = buildLayer(photo, plan, settings, plan.round, traits, restore = false).first
            val quick = attributesOf(photo.image, face, raw)
            if (clearlyWrongGender(quick, traits)) {
                Diagnostics.log { "  cand ${plan.candidate} round ${plan.round}: wrong gender before restoring (male %.2f), render $tRender ms".format(quick.maleProbability) }
                return Evaluated(plan, null, quick, 1f, null, genderOk = false, ageOk = false, beardOk = false, beardRestored = false)
            }
            // Restoring shifts the likeness a few hundredths at most: one far too close is not worth it.
            val rawSim = similarityOf(photo.image, face, raw)
            if (rawSim > cfg.passThreshold + RAW_SKIP_MARGIN) {
                Diagnostics.log { "  cand ${plan.candidate} round ${plan.round}: similarity %.3f before restoring, skipped | render $tRender ms".format(rawSim) }
                return Evaluated(plan, null, quick, rawSim, null, genderOk = genderOk(quick, traits), ageOk = false, beardOk = false, beardRestored = false)
            }
        }
        reporter?.sub("restoring detail and blending")
        val t1 = System.nanoTime()
        val (layer, beardRestored) = buildLayer(photo, plan, settings, plan.round, traits)
        val tLayer = (System.nanoTime() - t1) / 1_000_000
        reporter?.sub("checking gender, beard and likeness")
        val t2 = System.nanoTime()
        val attrs = models.attributes?.let { attributesOf(photo.image, face, layer) }
        val similarity = similarityOf(photo.image, face, layer)
        val before = info(photo, face).aligned128
        val change = if (before != null && rendered.space.aligned) {
            FacialHair.cost(before, Anonymizer.previewThrough(photo.image, layer, alignment128(face), ALIGNED))
        } else null
        val ageOk = !settings.keepAge || attrs == null || traits.age == null || abs(attrs.age - traits.age) <= cfg.ageTolerance
        val info = info(photo, face)
        // A drawn beard must really be there: judged on the composited face like the original's was.
        val drawnBeardOk = if (traits.beard && !plan.ownBeard && info.labels != null && layer.space.aligned == info.space.aligned) {
            val composite = layer.space.read(photo.image).blendFrom(layer.rgb, layer.alpha)
            FacialHair.analyse(composite, info.labels, info.keypoints)?.present == true
        } else true
        val newSkin = if (traits.skin != null && info.labels != null && rendered.space.aligned == info.space.aligned) {
            SkinTone.measure(rendered.image, info.labels, info.keypoints, info.notSkin)
        } else null
        val skinDistance = newSkin?.let { SkinTone.distance(it, traits.skin!!) }
        val skinOk = skinDistance == null || skinDistance <= SkinTone.MATCH
        val tCheck = (System.nanoTime() - t2) / 1_000_000
        Diagnostics.log {
            "  face %d round %d cand %d donors %s: sim %.3f male %.2f age %.0f skin %s hair %s%s | render %d ms, restore+blend %d ms, checks %d ms".format(
                face.index, plan.round, plan.candidate, plan.donors, similarity, attrs?.maleProbability ?: -1f, attrs?.age ?: -1f,
                skinDistance?.let { "%.2f".format(it) } ?: "-", change?.let { "%+.2f".format(it) } ?: "-", if (beardRestored) " (beard restored)" else "",
                tRender, tLayer, tCheck,
            )
        }
        return Evaluated(
            plan, layer, attrs, similarity, change,
            genderOk = genderOk(attrs, traits), ageOk = ageOk,
            beardOk = drawnBeardOk && (change == null || change <= if (beardRestored || !plan.ownBeard) cfg.beardToleranceRestored else FacialHair.TOLERANCE),
            beardRestored = beardRestored, skinOk = skinOk, approved = approved,
        )
    }

    /**
     * The finished face must read as the original's gender, by a margin no
     * larger than the original's own; for an unsure original, about as unsure.
     */
    private fun genderOk(got: Attributes?, traits: Traits): Boolean {
        got ?: return true
        if (!traits.genderCertain) return abs(got.maleProbability - traits.maleProbability) <= UNSURE_GENDER_DRIFT
        val margin = min(cfg.genderMargin, (abs(traits.maleProbability - 0.5f) - 0.05f).coerceAtLeast(0f))
        return if (traits.male) got.maleProbability >= 0.5f + margin else got.maleProbability <= 0.5f - margin
    }

    private fun clearlyWrongGender(got: Attributes, traits: Traits): Boolean = when {
        !traits.genderCertain -> abs(got.maleProbability - traits.maleProbability) > 0.45f
        traits.male -> got.maleProbability < 0.25f && traits.maleProbability > 0.6f
        else -> got.maleProbability > 0.75f && traits.maleProbability < 0.4f
    }

    private fun render(photo: PreparedPhoto, plan: FacePlan, level: Int, traits: Traits?): RenderedFace {
        val renderer = models.renderers.choose(plan.face)
        return photo.renders.getOrPut(renderKey(plan, level)) {
            renderer.render(RenderRequest(photo.image, plan.face, plan.target, level, plan.seed, traits))
        }
    }

    private fun renderKey(plan: FacePlan, level: Int) =
        key(plan.face, plan.target) + ":" + models.renderers.choose(plan.face).id + ":" + level

    // ---- rendering ----------------------------------------------------------------

    private fun key(face: FaceAnalysis, target: FloatArray) = "${face.index}:${target.contentHashCode()}"

    /**
     * Render, restore, colour-match and mask one face into a paintable layer.
     * The original's glasses frames are cut out of the paste mask, and so,
     * for a face with a beard, is its beard: the new face shows between them.
     * Returns the layer and whether a beard was put back.
     */
    private fun buildLayer(
        photo: PreparedPhoto, plan: FacePlan, settings: AnonymizeSettings, level: Int, traits: Traits,
        restore: Boolean = true,
    ): Pair<FaceLayer, Boolean> {
        val face = plan.face
        val r = settings.realism
        val rk = renderKey(plan, level)
        val rendered = render(photo, plan, level, traits)
        val restorer = models.restorers[r.restorer]
        val restored = if (restore && restorer != null && rendered.needsRestore && rendered.space.aligned && r.restoreStrength > 0f) {
            val raw = photo.restores.getOrPut("$rk:${r.restorer}:${r.fidelity}") { restorer.restore(rendered.image, r.fidelity) }
            rendered.image.copy().mixWith(raw, r.restoreStrength)
        } else rendered.image
        val original = rendered.space.read(photo.image)
        val info = info(photo, face)
        val sameSpace = info.space.aligned == rendered.space.aligned && info.space.size == rendered.space.size
        val maskCfg = r.maskConfig(extraGrow = 0.15f * level)
        val mask = photo.masks.getOrPut("${face.index}:${rendered.rendererId}:${rendered.space.aligned}:$maskCfg") {
            models.masker.build(
                original, coverage = FloatImage.mask(original.width, original.height, 1f), maskCfg, rendered.space.aligned,
                eyesIn(rendered.space, face), labels = if (sameSpace) info.labels else null,
            )
        }
        val alpha = if (rendered.ownsMask) rendered.coverage.copy() else mask.alpha.copy()
        if (!rendered.ownsMask) for (i in alpha.data.indices) alpha.data[i] = minOf(alpha.data[i], rendered.coverage.data[i])
        else mask.frames?.let { f -> for (i in alpha.data.indices) alpha.data[i] *= 1f - f.data[i] }
        // Renderers that choose their own area (profile inpainting) redraw the beard instead.
        val beard = info.beard?.takeIf { plan.ownBeard && sameSpace && !rendered.ownsMask && it.mask.width == alpha.width }
        if (beard != null) for (i in alpha.data.indices) alpha.data[i] *= 1f - beard.mask.data[i]
        // Skin statistics from skin only: a beard parsed as skin would drag the new face toward its colour.
        val skinMask = info.notSkin?.takeIf { sameSpace && it.width == mask.skin.width }?.let { ns ->
            FloatImage(mask.skin.width, mask.skin.height, 1, FloatArray(mask.skin.plane) { mask.skin.data[it] * (1f - ns.data[it]) })
        } ?: mask.skin
        val coloured = Compositor.colourMatch(restored, original, skinMask, r.skinToneMatch)
        // Skin over the smooth swap, placed by the new face's own features. Aligned faces only: sizes need the scale.
        val texture = if (restore && r.skinTexture > 0f && rendered.space.aligned && !rendered.ownsMask) {
            FaceLayer.Texture(r.skinTexture, settings.seed) { models.masker.parse(coloured)?.let { SkinTexture.regions(it, coloured.width) } }
        } else null
        return FaceLayer(rendered.space, coloured, alpha, LayerKind.RENDERED, layerSeed(plan, face), face.box.area, texture = texture) to (beard != null)
    }

    /**
     * The chosen face's layer with its fine detail redrawn. The first restorer
     * settles who the face is but leaves brows, nostrils and lips smooth; the
     * detailer, given that clean face, only adds what is missing. Done once per
     * chosen face, not per candidate.
     */
    private fun detailed(photo: PreparedPhoto, ev: Evaluated, settings: AnonymizeSettings): FaceLayer? {
        val layer = ev.layer ?: return null
        val detailer = models.detailer
        val strength = settings.realism.fineDetail
        if (detailer == null || strength <= 0f || !layer.space.aligned) return layer
        reporter?.step("drawing fine detail", 0.95f)
        val fine = photo.restores.getOrPut("fine:${renderKey(ev.plan, ev.plan.round)}:${layer.rgb.data.contentHashCode()}") {
            Diagnostics.timed("fine detail") { detailer.restoreLarge(layer.rgb, 1f) }
        }
        val size = fine.width
        val k = size.toDouble() / layer.space.size
        val shift = 0.5 * k - 0.5
        val space = WorkSpace(Affine(k, 0.0, shift, 0.0, k, shift).after(layer.space.toWork), size, layer.space.aligned)
        val base = ImageOps.resize(layer.rgb, size, size)
        // Detail only: the tone stays as it was matched to the photo.
        val drift = ImageOps.gaussianBlur(FloatImage(size, size, 3, FloatArray(fine.data.size) { fine.data[it] - base.data[it] }), 12f * k.toFloat())
        val rgb = FloatImage(size, size, 3, FloatArray(fine.data.size) {
            val b = base.data[it]
            (b + (fine.data[it] - drift.data[it] - b) * strength).coerceIn(0f, 255f)
        })
        val texture = layer.texture?.let { t ->
            FaceLayer.Texture(t.strength, t.seed) { models.masker.parse(rgb)?.let { SkinTexture.regions(it, size) } }
        }
        return FaceLayer(space, rgb, ImageOps.resize(layer.alpha, size, size), layer.kind, layer.seed, layer.order, texture = texture)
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

    /** Gender and age as the classifier sees the face with [layer] painted in, read exactly like the original was. */
    private fun attributesOf(image: PixelImage, face: FaceAnalysis, layer: FaceLayer): Attributes {
        val est = models.attributes!!
        return est.estimateViews(est.views(face.box, face.pose.roll).map { previewThrough(image, layer, it, est.cropSize, est.residualShrink) })
    }

    /** ArcFace similarity to the original of the face with [layer] painted in, at the original landmarks. */
    private fun similarityOf(image: PixelImage, face: FaceAnalysis, layer: FaceLayer): Float {
        val crop = FaceTemplates.align(face.keypoints, FaceTemplates.arcface(ARCFACE))
        return Embeddings.dot(models.embedder.embedAligned(previewThrough(image, layer, crop, ARCFACE)), face.embedding)
    }

    private fun alignment128(face: FaceAnalysis): Affine = FaceTemplates.align(face.keypoints, FaceTemplates.arcface(ALIGNED))

    private fun aligned128(image: PixelImage, face: FaceAnalysis): FloatImage =
        ImageOps.warpFromPixels(image, alignment128(face), ALIGNED, ALIGNED, Border.CONSTANT)

    private fun eyesIn(space: WorkSpace, face: FaceAnalysis): FloatArray {
        val k = keypointsIn(space, face)
        return floatArrayOf(k[0], k[1], k[2], k[3])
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

    /**
     * Fine-grained progress for the face being replaced: which candidate and
     * which step of it, within that face's share of the progress bar.
     */
    private class Reporter(val listener: ProgressListener?, val label: String, val from: Float, val to: Float) {
        private var done = 0
        private var budget = 1
        private var head = ""

        fun step(what: String, fraction: Float) {
            listener?.onProgress("$label: $what", from + (to - from) * fraction.coerceIn(0f, 1f))
        }

        fun candidate(tried: Int, maxTries: Int, round: Int) {
            done = tried
            budget = maxOf(maxTries, tried + 1)
            head = "trying new face ${tried + 1} of up to $budget" + if (round > 0) " (round ${round + 1})" else ""
            step(head, done.toFloat() / budget)
        }

        fun sub(what: String) = step("$head, $what", done.toFloat() / budget)
    }

    /** The face being replaced right now (the anonymizer runs one photo at a time). */
    @Volatile private var reporter: Reporter? = null

    companion object {
        /** The locked fake may resemble the face it was made from at most this much. */
        const val BOOTSTRAP_MAX_COS = 0.10f

        /** How far the new face's male probability may move from an unsure original's. */
        const val UNSURE_GENDER_DRIFT = 0.2f

        /** With "Only my face", a face at least this like the owner's is the owner (ArcFace, same person). */
        const val OWNER_MATCH = 0.40f

        /** A candidate this far above the pass threshold before restoring is not restored. */
        private const val RAW_SKIP_MARGIN = 0.15f

        /** Similarity a round of candidates can be expected to win back at most. */
        private const val HOPELESS_PER_ROUND = 0.08f


        private const val ARCFACE = 112
        private const val ALIGNED = 128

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
