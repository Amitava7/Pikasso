package com.pikasso.core.pipeline

import com.pikasso.core.composite.BiSeNetParser
import com.pikasso.core.composite.FaceMasker
import com.pikasso.core.composite.XSegOccluder
import com.pikasso.core.detect.CompositeDetector
import com.pikasso.core.detect.FaceDetector
import com.pikasso.core.detect.ScrfdDetector
import com.pikasso.core.identity.ArcFaceEmbedder
import com.pikasso.core.identity.DonorBank
import com.pikasso.core.identity.GenderAgeEstimator
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelRegistry
import com.pikasso.core.pose.KeypointPoseEstimator
import com.pikasso.core.pose.Landmark3dPoseEstimator
import com.pikasso.core.render.DiffusionConfig
import com.pikasso.core.render.DiffusionProfileRenderer
import com.pikasso.core.render.FaceRenderer
import com.pikasso.core.render.InSwapperRenderer
import com.pikasso.core.render.PromptBank
import com.pikasso.core.render.RendererRouter
import com.pikasso.core.restore.FaceRestorer
import com.pikasso.core.restore.OnnxFaceRestorer
import com.pikasso.core.restore.RestorerKind
import com.pikasso.core.verify.ArcFaceVerifier

/**
 * Wires the default implementation of every stage from installed model files.
 * Optional models that are missing degrade gracefully: no 1k3d68 means pose
 * from keypoints, no parser or occluder means an elliptical mask, no profile
 * renderer files means profiles go through InSwapper and lean on verification.
 */
object PipelineFactory {

    /** Cached so the emap matrix is read from the 555 MB model only once per process. */
    @Volatile private var emapCache: Pair<String, FloatArray>? = null

    fun build(
        registry: ModelRegistry,
        extraDetectors: List<FaceDetector> = emptyList(),
        profileRenderer: FaceRenderer? = null,
        emapLoader: ((java.io.File) -> FloatArray)? = null,
        diffusion: DiffusionConfig = DiffusionConfig(),
        /** Synthetic identities new faces are rotated toward; the bank bundled with the library by default. */
        donors: DonorBank? = bundledDonors,
    ): PipelineModels {
        val env = registry.env
        val scrfd = ScrfdDetector(env, registry.session(ModelCatalog.SCRFD))
        val detector: FaceDetector = if (extraDetectors.isEmpty()) scrfd else CompositeDetector(listOf(scrfd) + extraDetectors)
        val pose = if (registry.has(ModelCatalog.LANDMARK_3D)) {
            Landmark3dPoseEstimator(env, registry.session(ModelCatalog.LANDMARK_3D))
        } else KeypointPoseEstimator()
        val embedder = ArcFaceEmbedder(env, registry.session(ModelCatalog.ARCFACE))
        val attributes = if (registry.has(ModelCatalog.GENDER_AGE)) GenderAgeEstimator(env, registry.session(ModelCatalog.GENDER_AGE)) else null

        val swapperFile = registry.file(ModelCatalog.INSWAPPER)
        val emap = emapCache?.takeIf { it.first == swapperFile.absolutePath }?.second
            ?: (emapLoader ?: InSwapperRenderer::loadEmap)(swapperFile).also { emapCache = swapperFile.absolutePath to it }
        val inswapper = InSwapperRenderer(env, registry.session(ModelCatalog.INSWAPPER), emap)

        val restorers = LinkedHashMap<RestorerKind, FaceRestorer>()
        mapOf(
            RestorerKind.CODEFORMER to ModelCatalog.CODEFORMER,
            RestorerKind.GFPGAN to ModelCatalog.GFPGAN,
            RestorerKind.GPEN to ModelCatalog.GPEN,
        ).forEach { (kind, spec) ->
            if (registry.has(spec)) restorers[kind] = LazyRestorer(kind) { OnnxFaceRestorer(env, registry.session(spec), kind) }
        }
        // The 1024 model keeps large photos sharp; without it the 512 one does, when installed.
        val detailer = if (registry.has(ModelCatalog.GPEN_1024)) {
            LazyRestorer(RestorerKind.GPEN) { OnnxFaceRestorer(env, registry.session(ModelCatalog.GPEN_1024), RestorerKind.GPEN) }
        } else restorers[RestorerKind.GPEN]
        val parser = if (registry.has(ModelCatalog.BISENET)) BiSeNetParser(env, registry.session(ModelCatalog.BISENET)) else null
        val occluder = if (registry.has(ModelCatalog.XSEG)) XSegOccluder(env, registry.session(ModelCatalog.XSEG)) else null
        val masker = FaceMasker(parser, occluder)
        val profile = profileRenderer ?: diffusionRenderer(registry, masker, diffusion)
        val renderers = RendererRouter(listOfNotNull(inswapper, profile))
        val verifier = ArcFaceVerifier(scrfd, embedder)
        return PipelineModels(detector, pose, embedder, attributes, renderers, restorers, masker, verifier, donors, detailer)
    }

    /** Read once per process: 150 small vectors. */
    val bundledDonors: DonorBank? by lazy { DonorBank.bundled() }

    /**
     * The diffusion profile renderer, when all of its exported files are
     * installed. Its sessions open on first use: the UNet alone is 3.4 GB in
     * memory, and photos without profiles never need it.
     */
    fun diffusionRenderer(registry: ModelRegistry, masker: FaceMasker, config: DiffusionConfig = DiffusionConfig()): DiffusionProfileRenderer? {
        if (!ModelCatalog.PROFILE_SET.all { registry.has(it) }) return null
        val prompts = PromptBank.read(registry.file(ModelCatalog.PROFILE_PROMPTS))
        return DiffusionProfileRenderer(
            registry.env,
            unet = { registry.session(ModelCatalog.PROFILE_UNET) },
            vaeEncoder = { registry.session(ModelCatalog.PROFILE_VAE_ENCODER) },
            vaeDecoder = { registry.session(ModelCatalog.PROFILE_VAE_DECODER) },
            faceIdProjection = { registry.session(ModelCatalog.PROFILE_FACEID_PROJ) },
            prompts = prompts, masker = masker, config = config,
        )
    }

    /** Opens a restorer's session the first time it is used, so unused ones cost no memory. */
    private class LazyRestorer(override val kind: RestorerKind, make: () -> FaceRestorer) : FaceRestorer {
        private val inner by lazy(make)
        override fun restore(face: com.pikasso.core.image.FloatImage, fidelity: Float) = inner.restore(face, fidelity)
        override fun restoreLarge(face: com.pikasso.core.image.FloatImage, fidelity: Float) = inner.restoreLarge(face, fidelity)
    }
}
