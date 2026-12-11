package com.pikasso.core.render

import com.pikasso.core.face.FaceAnalysis
import com.pikasso.core.geometry.Affine
import com.pikasso.core.geometry.FaceTemplates
import com.pikasso.core.image.Border
import com.pikasso.core.image.FloatImage
import com.pikasso.core.image.ImageOps
import com.pikasso.core.image.PixelImage
import kotlin.math.max

/**
 * The square working canvas one face is rendered, restored and masked in.
 * [toWork] maps photo pixels into it. Faces that can be aligned by their five
 * landmarks use the FFHQ layout the restorers were trained on; profiles, whose
 * landmarks collapse, use a box-centred crop turned upright by the head roll.
 */
class WorkSpace(val toWork: Affine, val size: Int, val aligned: Boolean) {
    val toImage: Affine by lazy { toWork.inverse() }

    fun read(image: PixelImage, border: Border = Border.REPLICATE): FloatImage =
        ImageOps.warpFromPixels(image, toWork, size, size, border)

    companion object {
        const val SIZE = 512

        fun ffhq(face: FaceAnalysis, size: Int = SIZE) =
            WorkSpace(FaceTemplates.align(face.keypoints, FaceTemplates.ffhq(size)), size, aligned = true)

        /** Box-centred and roll-corrected; [margin] is the crop side over the face size. */
        fun boxCentred(face: FaceAnalysis, size: Int = SIZE, margin: Double = 1.6): WorkSpace {
            val lm = face.landmarks68
            val box = if (lm != null) {
                val xy = FloatArray(68 * 2) { i -> lm[(i / 2) * 3 + (i % 2)] }
                com.pikasso.core.geometry.Box.around(xy)
            } else face.box
            val faceSize = max(box.width, box.height).toDouble().coerceAtLeast(8.0)
            val m = Affine.centreCrop(box.cx.toDouble(), box.cy.toDouble(), size, size / (faceSize * margin), -face.pose.roll.toDouble())
            return WorkSpace(m, size, aligned = false)
        }
    }
}

/** What a renderer hands back: the new face over the original, in its work space. */
class RenderedFace(
    val space: WorkSpace,
    /** RGB 0..255: the rendered face where [coverage] > 0, the original elsewhere. */
    val image: FloatImage,
    /** 0..1: where the renderer actually produced pixels (its crop's footprint, feathered). */
    val coverage: FloatImage,
    val rendererId: String,
    /** Renderers that already restore detail (diffusion) can skip the restorer. */
    val needsRestore: Boolean = true,
    /**
     * The renderer's own aligned input and output (ArcFace layout, same size),
     * when it has them: cheap to compare for things like facial hair before the
     * expensive restore and compositing.
     */
    val alignedBefore: FloatImage? = null,
    val alignedAfter: FloatImage? = null,
    /**
     * True when [coverage] is already the exact paste mask (a renderer that
     * regenerates a region it chose itself, like inpainting): the compositor
     * then pastes it as is instead of cutting it to the original face outline.
     */
    val ownsMask: Boolean = false,
)

class RenderRequest(
    val image: PixelImage,
    val face: FaceAnalysis,
    /** Unit-length ArcFace embedding of the identity to render. */
    val target: FloatArray,
    /** Escalation level: 0 normal, higher means "change it more". */
    val strength: Int = 0,
    val seed: Long = 0,
    /** What the new face must keep (gender, beard, glasses), when known. */
    val traits: com.pikasso.core.identity.Traits? = null,
)

/** Replaces the identity of one face. Swappable: InSwapper, diffusion, anything else. */
interface FaceRenderer {
    val id: String

    /** At most this many identity candidates are rendered per face per round (the search tries several). */
    val maxCandidates: Int get() = Int.MAX_VALUE

    /** True when this renderer can handle the face's pose. */
    fun accepts(face: FaceAnalysis): Boolean
    fun render(request: RenderRequest): RenderedFace

    /** The work space [render] puts this face in (the pipeline analyses the original there too). */
    fun workSpace(face: FaceAnalysis): WorkSpace = WorkSpace.ffhq(face)
}

/**
 * Picks a renderer by pose: the first in [preferred] that accepts the face,
 * else the first that is available at all (the verifier catches failures).
 */
class RendererRouter(private val preferred: List<FaceRenderer>) {
    init {
        require(preferred.isNotEmpty()) { "no face renderer installed" }
    }

    fun choose(face: FaceAnalysis): FaceRenderer = preferred.firstOrNull { it.accepts(face) } ?: preferred.first()

    val renderers: List<FaceRenderer> get() = preferred
}
