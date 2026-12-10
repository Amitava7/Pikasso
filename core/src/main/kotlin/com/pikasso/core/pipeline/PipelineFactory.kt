package com.pikasso.core.pipeline

import com.pikasso.core.composite.BiSeNetParser
import com.pikasso.core.composite.FaceMasker
import com.pikasso.core.composite.XSegOccluder
import com.pikasso.core.detect.CompositeDetector
import com.pikasso.core.detect.FaceDetector
import com.pikasso.core.detect.ScrfdDetector
import com.pikasso.core.identity.ArcFaceEmbedder
import com.pikasso.core.identity.GenderAgeEstimator
import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelRegistry
import com.pikasso.core.pose.KeypointPoseEstimator
import com.pikasso.core.pose.Landmark3dPoseEstimator
import com.pikasso.core.render.FaceRenderer
import com.pikasso.core.render.InSwapperRenderer
import com.pikasso.core.render.RendererRouter
import com.pikasso.core.restore.FaceRestorer
import com.pikasso.core.restore.OnnxFaceRestorer
import com.pikasso.core.restore.RestorerKind
import com.pikasso.core.verify.ArcFaceVerifier

/**
 * Wires the default implementation of every stage from installed model files.
 * Optional models that are missing degrade gracefully: no 1k3d68 means pose
 * from keypoints, no parser or occluder means an elliptical mask, no profile
 * renderer means profiles go through InSwapper and lean on verification.
 */
object PipelineFactory {

    /** Cached so the emap matrix is read from the 555 MB model only once per process. */
    @Volatile private var emapCache: Pair<String, FloatArray>? = null

    fun build(
        registry: ModelRegistry,
        extraDetectors: List<FaceDetector> = emptyList(),
        profileRenderer: FaceRenderer? = null,
        emapLoader: ((java.io.File) -> FloatArray)? = null,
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
        val renderers = RendererRouter(listOfNotNull(inswapper, profileRenderer))

        val restorers = LinkedHashMap<RestorerKind, FaceRestorer>()
        mapOf(
            RestorerKind.CODEFORMER to ModelCatalog.CODEFORMER,
            RestorerKind.GFPGAN to ModelCatalog.GFPGAN,
            RestorerKind.GPEN to ModelCatalog.GPEN,
        ).forEach { (kind, spec) ->
            if (registry.has(spec)) restorers[kind] = LazyRestorer(kind) { OnnxFaceRestorer(env, registry.session(spec), kind) }
        }
        val parser = if (registry.has(ModelCatalog.BISENET)) BiSeNetParser(env, registry.session(ModelCatalog.BISENET)) else null
        val occluder = if (registry.has(ModelCatalog.XSEG)) XSegOccluder(env, registry.session(ModelCatalog.XSEG)) else null
        val masker = FaceMasker(parser, occluder)
        val verifier = ArcFaceVerifier(scrfd, embedder)
        return PipelineModels(detector, pose, embedder, attributes, renderers, restorers, masker, verifier)
    }

    /** Opens a restorer's session the first time it is used, so unused ones cost no memory. */
    private class LazyRestorer(override val kind: RestorerKind, make: () -> FaceRestorer) : FaceRestorer {
        private val inner by lazy(make)
        override fun restore(face: com.pikasso.core.image.FloatImage, fidelity: Float) = inner.restore(face, fidelity)
    }
}
