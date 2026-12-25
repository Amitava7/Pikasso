package com.pikasso.core.ml

/**
 * Every model file the pipeline can use, where it comes from and what it is
 * licensed under. The app downloads from [ModelSpec.source] on first launch
 * (or copies from a folder the user picks); the desktop tests read the same
 * list. URLs and file locations can be overridden in the app's settings.
 */
enum class ModelRole {
    DETECTOR, LANDMARKS, POSE, IDENTITY, ATTRIBUTES, SWAPPER, PROFILE_RENDERER, RESTORER, PARSER, OCCLUDER,
}

sealed interface ModelSource {
    /** A file served directly; downloads resume with HTTP Range requests. */
    data class Url(val url: String) : ModelSource

    /** One file inside a zip archive (the archive is downloaded once and unpacked). */
    data class ZipEntry(val archive: ArchiveSpec, val entry: String) : ModelSource

    /** No public download: produced by tools/export_profile_models.py and loaded from a folder. */
    data class Exported(val tool: String) : ModelSource
}

data class ArchiveSpec(val id: String, val url: String, val sizeBytes: Long, val sha256: String)

data class ModelSpec(
    val id: String,
    val fileName: String,
    val role: ModelRole,
    val source: ModelSource,
    val sizeBytes: Long,
    val sha256: String?,
    val licence: String,
    val origin: String,
    val required: Boolean,
    val description: String,
)

object ModelCatalog {
    private const val FACEFUSION = "https://huggingface.co/facefusion"

    val BUFFALO_L = ArchiveSpec(
        id = "buffalo_l",
        url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        sizeBytes = 288_621_354L,
        sha256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
    )

    private const val INSIGHTFACE_LICENCE =
        "InsightFace pretrained models: non-commercial research use only"

    val SCRFD = ModelSpec(
        id = "scrfd_10g", fileName = "det_10g.onnx", role = ModelRole.DETECTOR,
        source = ModelSource.ZipEntry(BUFFALO_L, "det_10g.onnx"),
        sizeBytes = 16_923_827L, sha256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        licence = INSIGHTFACE_LICENCE, origin = "InsightFace buffalo_l (SCRFD-10GF with keypoints)",
        required = true, description = "Face detector",
    )

    val ARCFACE = ModelSpec(
        id = "arcface_w600k_r50", fileName = "w600k_r50.onnx", role = ModelRole.IDENTITY,
        source = ModelSource.ZipEntry(BUFFALO_L, "w600k_r50.onnx"),
        sizeBytes = 174_383_860L, sha256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        licence = INSIGHTFACE_LICENCE, origin = "InsightFace buffalo_l (ArcFace ResNet-50, WebFace600K)",
        required = true, description = "Identity embedding and verification",
    )

    val GENDER_AGE = ModelSpec(
        id = "genderage", fileName = "genderage.onnx", role = ModelRole.ATTRIBUTES,
        source = ModelSource.ZipEntry(BUFFALO_L, "genderage.onnx"),
        sizeBytes = 1_322_532L, sha256 = "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
        licence = INSIGHTFACE_LICENCE, origin = "InsightFace buffalo_l",
        required = true, description = "Gender and age, so new faces keep them",
    )

    val LANDMARK_3D = ModelSpec(
        id = "landmark_3d68", fileName = "1k3d68.onnx", role = ModelRole.POSE,
        source = ModelSource.ZipEntry(BUFFALO_L, "1k3d68.onnx"),
        sizeBytes = 143_607_619L, sha256 = "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
        licence = INSIGHTFACE_LICENCE, origin = "InsightFace buffalo_l (3D 68-point landmarks)",
        required = true, description = "68 3D landmarks and head pose (yaw, pitch, roll)",
    )

    val INSWAPPER = ModelSpec(
        id = "inswapper_128", fileName = "inswapper_128.onnx", role = ModelRole.SWAPPER,
        source = ModelSource.Url("$FACEFUSION/models-3.0.0/resolve/main/inswapper_128.onnx"),
        sizeBytes = 555_303_150L, sha256 = "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
        licence = "InsightFace inswapper: non-commercial research use only",
        origin = "InsightFace inswapper_128, mirrored by FaceFusion on Hugging Face",
        required = true, description = "Face renderer for |yaw| up to 60 degrees",
    )

    val CODEFORMER = ModelSpec(
        id = "codeformer", fileName = "codeformer.onnx", role = ModelRole.RESTORER,
        source = ModelSource.Url("$FACEFUSION/models-3.0.0/resolve/main/codeformer.onnx"),
        sizeBytes = 376_951_650L, sha256 = "21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f",
        licence = "S-Lab License 1.0: non-commercial use only",
        origin = "CodeFormer (sczhou), ONNX export by FaceFusion",
        required = true, description = "Detail restorer with a fidelity control (default)",
    )

    val GFPGAN = ModelSpec(
        id = "gfpgan_1.4", fileName = "gfpgan_1.4.onnx", role = ModelRole.RESTORER,
        source = ModelSource.Url("$FACEFUSION/models-3.0.0/resolve/main/gfpgan_1.4.onnx"),
        sizeBytes = 340_299_087L, sha256 = "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
        licence = "Apache-2.0 (GFPGAN repository)",
        origin = "GFPGAN v1.4 (TencentARC), ONNX export by FaceFusion",
        required = false, description = "Alternative detail restorer",
    )

    val GPEN = ModelSpec(
        id = "gpen_bfr_512", fileName = "gpen_bfr_512.onnx", role = ModelRole.RESTORER,
        source = ModelSource.Url("$FACEFUSION/models-3.0.0/resolve/main/gpen_bfr_512.onnx"),
        sizeBytes = 284_340_240L, sha256 = "d5f066b9068a8b74217f9712e28e875a6144629b108a6f7355acbdb3a2832c54",
        licence = "GPEN: non-commercial use only (Alibaba DAMO academic licence)",
        origin = "GPEN-BFR-512 (yangxy), ONNX export by FaceFusion",
        required = false, description = "Alternative detail restorer",
    )

    /** Second pass over the restored face: brow hairs, lashes, nostril edges and lip creases, at twice the size. */
    val GPEN_1024 = ModelSpec(
        id = "gpen_bfr_1024", fileName = "gpen_bfr_1024.onnx", role = ModelRole.RESTORER,
        source = ModelSource.Url("$FACEFUSION/models-3.0.0/resolve/main/gpen_bfr_1024.onnx"),
        sizeBytes = 285_203_703L, sha256 = "bcd31aa52110a2005efc96abbab4546d57e42482648f08715b552423d96b381b",
        licence = "GPEN: non-commercial use only (Alibaba DAMO academic licence)",
        origin = "GPEN-BFR-1024 (yangxy), ONNX export by FaceFusion",
        required = true, description = "Fine detail: brows, lashes, nostrils and lips",
    )

    val BISENET = ModelSpec(
        id = "bisenet_resnet_34", fileName = "bisenet_resnet_34.onnx", role = ModelRole.PARSER,
        source = ModelSource.Url("$FACEFUSION/models-3.0.0/resolve/main/bisenet_resnet_34.onnx"),
        sizeBytes = 93_632_546L, sha256 = "4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96",
        licence = "MIT (face-parsing.PyTorch, trained on CelebAMask-HQ: non-commercial dataset terms)",
        origin = "BiSeNet face parser (zllrunning/yakhyo), ONNX by FaceFusion",
        required = true, description = "Face parsing: keeps hair, glasses edges, ears and neck original",
    )

    val XSEG = ModelSpec(
        id = "xseg_1", fileName = "xseg_1.onnx", role = ModelRole.OCCLUDER,
        source = ModelSource.Url("$FACEFUSION/models-3.1.0/resolve/main/xseg_1.onnx"),
        sizeBytes = 70_324_286L, sha256 = "c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3",
        licence = "No licence stated for the weights (FaceFusion); XSeg architecture from DeepFaceLab (GPL-3.0)",
        origin = "XSeg occlusion model, FaceFusion",
        required = true, description = "Occlusion mask: hands, masks, objects in front of the face",
    )

    val FACE_LANDMARKER = ModelSpec(
        id = "mediapipe_face_landmarker", fileName = "face_landmarker.task", role = ModelRole.LANDMARKS,
        source = ModelSource.Url("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
        sizeBytes = 3_758_596L, sha256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        licence = "Apache-2.0", origin = "Google MediaPipe Face Landmarker v1 (float16)",
        required = false, description = "Second detector with 478 3D landmarks and head pose (Android only)",
    )

    // ---- profile renderer (diffusion inpainting), produced by tools/export_profile_models.py ----

    private val EXPORT = ModelSource.Exported("tools/export_profile_models.py")
    private const val SD_LICENCE =
        "CreativeML OpenRAIL-M (Stable Diffusion 1.5 inpainting); LCM-LoRA: OpenRAIL++; IP-Adapter-FaceID: non-commercial research only"

    val PROFILE_UNET = ModelSpec(
        id = "profile_unet", fileName = "profile_unet.onnx", role = ModelRole.PROFILE_RENDERER,
        source = EXPORT, sizeBytes = 0, sha256 = null, licence = SD_LICENCE,
        origin = "SD 1.5 inpainting UNet with IP-Adapter-FaceID and LCM-LoRA merged (fp16 weights, fp32 compute)",
        required = false, description = "Diffusion inpainting for profiles and steep pitch",
    )
    val PROFILE_VAE_ENCODER = ModelSpec(
        id = "profile_vae_encoder", fileName = "profile_vae_encoder.onnx", role = ModelRole.PROFILE_RENDERER,
        source = EXPORT, sizeBytes = 0, sha256 = null, licence = SD_LICENCE,
        origin = "SD 1.5 VAE encoder", required = false, description = "Profile renderer: image to latents",
    )
    val PROFILE_VAE_DECODER = ModelSpec(
        id = "profile_vae_decoder", fileName = "profile_vae_decoder.onnx", role = ModelRole.PROFILE_RENDERER,
        source = EXPORT, sizeBytes = 0, sha256 = null, licence = SD_LICENCE,
        origin = "SD 1.5 VAE decoder", required = false, description = "Profile renderer: latents to image",
    )
    val PROFILE_FACEID_PROJ = ModelSpec(
        id = "profile_faceid_proj", fileName = "profile_faceid_proj.onnx", role = ModelRole.PROFILE_RENDERER,
        source = EXPORT, sizeBytes = 0, sha256 = null, licence = SD_LICENCE,
        origin = "IP-Adapter-FaceID projection (ArcFace embedding to 4 tokens)",
        required = false, description = "Profile renderer: identity conditioning",
    )
    val PROFILE_PROMPTS = ModelSpec(
        id = "profile_prompts", fileName = "profile_prompts.bin", role = ModelRole.PROFILE_RENDERER,
        source = EXPORT, sizeBytes = 0, sha256 = null, licence = SD_LICENCE,
        origin = "CLIP text embeddings for the fixed prompts, precomputed",
        required = false, description = "Profile renderer: prompt embeddings",
    )

    val ALL: List<ModelSpec> = listOf(
        SCRFD, ARCFACE, GENDER_AGE, LANDMARK_3D, INSWAPPER, CODEFORMER, GFPGAN, GPEN, GPEN_1024, BISENET, XSEG,
        FACE_LANDMARKER, PROFILE_UNET, PROFILE_VAE_ENCODER, PROFILE_VAE_DECODER, PROFILE_FACEID_PROJ, PROFILE_PROMPTS,
    )

    val PROFILE_SET = listOf(PROFILE_UNET, PROFILE_VAE_ENCODER, PROFILE_VAE_DECODER, PROFILE_FACEID_PROJ, PROFILE_PROMPTS)

    fun byId(id: String): ModelSpec? = ALL.firstOrNull { it.id == id }
}
