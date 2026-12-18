package com.pikasso.core.pipeline

import com.pikasso.core.identity.Embeddings
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.Json
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64

/**
 * A saved recipe: every setting, plus (in "same fake person" mode) the locked
 * target embedding, so later photos get exactly the same fake identity, and a
 * small PNG of the fake face so the list can show who it is.
 *
 * The locked embedding is the *new* identity, never the original person's; it
 * is stored bit-exact as base64 little-endian float32.
 */
@Serializable
data class Preset(
    val format: Int = FORMAT,
    val id: String,
    val name: String,
    val createdAt: Long,
    val settings: AnonymizeSettings,
    @Serializable(with = EmbeddingSerializer::class)
    @SerialName("lockedEmbedding")
    val lockedEmbedding: FloatArray? = null,
    /** PNG bytes, base64. */
    val thumbnailPng: String? = null,
    /**
     * With "Only my face": the owner's own face (its ArcFace embedding), so
     * batches change only that person. Stays in the app; included if the
     * preset is exported.
     */
    @Serializable(with = EmbeddingSerializer::class)
    val ownerEmbedding: FloatArray? = null,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is Preset) return false
        return format == other.format && id == other.id && name == other.name && createdAt == other.createdAt &&
            settings == other.settings && thumbnailPng == other.thumbnailPng &&
            (lockedEmbedding?.contentEquals(other.lockedEmbedding) ?: (other.lockedEmbedding == null)) &&
            (ownerEmbedding?.contentEquals(other.ownerEmbedding) ?: (other.ownerEmbedding == null))
    }

    override fun hashCode(): Int {
        var h = id.hashCode()
        h = 31 * h + name.hashCode()
        h = 31 * h + settings.hashCode()
        h = 31 * h + (lockedEmbedding?.contentHashCode() ?: 0)
        return h
    }

    companion object {
        const val FORMAT = 1
    }
}

object PresetCodec {
    private val json = Json {
        prettyPrint = true
        ignoreUnknownKeys = true // presets written by a newer app still load
        encodeDefaults = true
    }

    fun encode(preset: Preset): String = json.encodeToString(Preset.serializer(), preset)

    fun decode(text: String): Preset {
        val p = json.decodeFromString(Preset.serializer(), text)
        require(p.format <= Preset.FORMAT) { "preset format ${p.format} is newer than this app understands" }
        require(p.name.isNotBlank()) { "preset has no name" }
        p.lockedEmbedding?.let { e ->
            require(e.size == 512) { "locked embedding must have 512 values, has ${e.size}" }
            require(e.all { it.isFinite() }) { "locked embedding contains invalid numbers" }
            require(Embeddings.norm(e) > 0.5f) { "locked embedding is not a valid identity" }
        }
        return p
    }

    /** Several presets in one file, for export and import. */
    @Serializable
    private data class Bundle(val presets: List<Preset>)

    fun encodeAll(presets: List<Preset>): String = json.encodeToString(Bundle.serializer(), Bundle(presets))

    fun decodeAll(text: String): List<Preset> {
        val trimmed = text.trimStart()
        return if (trimmed.startsWith("{") && trimmed.contains("\"presets\"")) {
            json.decodeFromString(Bundle.serializer(), text).presets.map { decode(encode(it)) }
        } else listOf(decode(text))
    }
}

/** FloatArray as base64 little-endian float32: exact and compact. Null is handled by the plugin. */
object EmbeddingSerializer : KSerializer<FloatArray> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("Embedding", PrimitiveKind.STRING)

    override fun serialize(encoder: Encoder, value: FloatArray) {
        val bb = ByteBuffer.allocate(value.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in value) bb.putFloat(v)
        encoder.encodeString(Base64.getEncoder().encodeToString(bb.array()))
    }

    override fun deserialize(decoder: Decoder): FloatArray {
        val bytes = Base64.getDecoder().decode(decoder.decodeString())
        require(bytes.size % 4 == 0) { "embedding bytes not a multiple of 4" }
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(fb.remaining()).also { fb.get(it) }
    }
}
