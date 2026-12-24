package com.pikasso.core.pipeline

import com.pikasso.core.identity.Embeddings
import com.pikasso.core.identity.Prng
import com.pikasso.core.restore.RestorerKind
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class PresetCodecTest {

    private fun embedding(seed: Long): FloatArray {
        val r = Prng(seed)
        return Embeddings.normalised(FloatArray(512) { r.nextGaussian().toFloat() })
    }

    private fun preset(embedding: FloatArray? = embedding(1)) = Preset(
        id = "4f1c2a",
        name = "Holiday — Alex 🎲",
        createdAt = 1_765_000_000_000L,
        settings = AnonymizeSettings(
            difference = 72.5f,
            seed = -8_123_456_789L,
            keepAge = false,
            identityMode = IdentityMode.SAME_FAKE,
            faces = FaceSelection.LARGEST,
            realism = RealismSettings(RestorerKind.GPEN, 0.55f, 0.35f, 0.6f, -0.2f, 0.8f, 0.4f),
        ),
        lockedEmbedding = embedding,
        thumbnailPng = "iVBORw0KGgo=",
    )

    @Test
    fun roundTripIsExact() {
        val p = preset()
        val back = PresetCodec.decode(PresetCodec.encode(p))
        assertEquals(p, back)
        // Bit-exact embedding: the same fake must come back, not an approximation.
        assertContentEquals(p.lockedEmbedding, back.lockedEmbedding)
    }

    @Test
    fun embeddingKeepsAwkwardFloatsBitExact() {
        val e = embedding(2)
        e[0] = -0.0f
        e[1] = Float.MIN_VALUE
        e[2] = 1.1754942E-38f // subnormal
        val back = PresetCodec.decode(PresetCodec.encode(preset(e))).lockedEmbedding!!
        for (i in e.indices) assertEquals(e[i].toRawBits(), back[i].toRawBits(), "index $i")
    }

    @Test
    fun presetWithoutLockedIdentity() {
        val p = preset(null).copy(settings = AnonymizeSettings(identityMode = IdentityMode.EACH_OWN))
        val text = PresetCodec.encode(p)
        val back = PresetCodec.decode(text)
        assertNull(back.lockedEmbedding)
        assertEquals(p, back)
    }

    @Test
    fun bundleRoundTripAndSingleImport() {
        val list = listOf(preset(), preset(null).copy(id = "b", name = "Second"))
        assertEquals(list, PresetCodec.decodeAll(PresetCodec.encodeAll(list)))
        // A single exported preset imports as a list of one.
        assertEquals(listOf(list[0]), PresetCodec.decodeAll(PresetCodec.encode(list[0])))
    }

    @Test
    fun ignoresUnknownFieldsFromNewerVersions() {
        val text = PresetCodec.encode(preset()).replaceFirst("{", "{\n  \"futureField\": {\"x\": 1},")
        assertEquals(preset(), PresetCodec.decode(text))
    }

    @Test
    fun missingSettingsUseDefaults() {
        val p = PresetCodec.decode("""{"id":"x","name":"Minimal","createdAt":1,"settings":{}}""")
        assertEquals(AnonymizeSettings(), p.settings)
        assertEquals(Preset.FORMAT, p.format)
    }

    @Test
    fun presetsFromBeforeKeepAgeStillLoad() {
        // Older presets called the toggle "Keep gender & age"; gender is now always kept.
        val old = PresetCodec.decode("""{"id":"x","name":"Old","createdAt":1,"settings":{"keepGenderAge":false}}""")
        assertEquals(false, old.settings.keepAge)
        val text = PresetCodec.encode(old)
        assertTrue(text.contains("\"keepAge\": false"))
        assertEquals(old, PresetCodec.decode(text))
    }

    @Test
    fun onlyMyFacePresetKeepsTheOwnersFace() {
        val p = preset().copy(
            settings = AnonymizeSettings(faces = FaceSelection.MINE, change = ChangeLevel.LIGHT, difference = 50f),
            ownerEmbedding = embedding(9),
        )
        val back = PresetCodec.decode(PresetCodec.encode(p))
        assertEquals(p, back)
        assertEquals(ChangeLevel.LIGHT, back.settings.change)
        // Presets from before change levels load as Strong, the old behaviour.
        assertEquals(ChangeLevel.STRONG, PresetCodec.decode("""{"id":"x","name":"Old","createdAt":1,"settings":{}}""").settings.change)
    }

    @Test
    fun pickedLookIsPinnedAndSurvivesSaving() {
        val look = AnonymizeSettings.pickedLook()
        assertTrue(look.ownLook)
        assertEquals(look, PresetCodec.decode(PresetCodec.encode(preset().copy(settings = look))).settings)
        // The pinned people must exist and be men, or every photo would silently get another face.
        val bank = com.pikasso.core.identity.DonorBank.bundled()!!
        for (id in listOf(look.look!!.first, look.look!!.second)) {
            assertEquals(id, bank.donors[id].id)
            assertTrue(bank.donors[id].male)
        }
        assertTrue(!AnonymizeSettings().ownLook)
        assertTrue(!look.copy(faces = FaceSelection.ALL).ownLook, "other people never get the owner's pick unchecked")
    }

    @Test
    fun changeLevelsLoosenTheThresholds() {
        val base = PipelineConfig()
        assertEquals(base, base.forLevel(ChangeLevel.STRONG))
        val light = base.forLevel(ChangeLevel.LIGHT)
        assertTrue(light.targetSimilarity > base.forLevel(ChangeLevel.MEDIUM).targetSimilarity)
        assertTrue(light.passThreshold > light.targetSimilarity)
        assertTrue(!light.drawnBeardFallback, "a light change always keeps the person's own beard")
    }

    @Test
    fun rejectsBadPresets() {
        val good = PresetCodec.encode(preset())
        assertFailsWith<IllegalArgumentException> { PresetCodec.decode(good.replace("\"format\": 1", "\"format\": 2")) }
        assertFailsWith<IllegalArgumentException> { PresetCodec.decode(good.replace("Holiday — Alex 🎲", "  ")) }
        // Wrong number of values.
        val short = PresetCodec.encode(preset(embedding(3).copyOf(100)).copy())
        assertFailsWith<IllegalArgumentException> { PresetCodec.decode(short) }
        // NaN inside the identity.
        val nan = embedding(4).also { it[7] = Float.NaN }
        assertFailsWith<IllegalArgumentException> { PresetCodec.decode(PresetCodec.encode(preset(nan))) }
        // All zeros is not an identity.
        assertFailsWith<IllegalArgumentException> { PresetCodec.decode(PresetCodec.encode(preset(FloatArray(512)))) }
        // Out-of-range "How different".
        assertFailsWith<IllegalArgumentException> { PresetCodec.decode(good.replace("\"difference\": 72.5", "\"difference\": 120.0")) }
        // Not JSON at all.
        assertFailsWith<Exception> { PresetCodec.decode("not a preset") }
    }

    @Test
    fun encodedPresetIsReadableJson() {
        val text = PresetCodec.encode(preset())
        assertTrue(text.contains("\"name\": \"Holiday — Alex 🎲\""))
        assertTrue(text.contains("\"identityMode\": \"SAME_FAKE\""))
        assertTrue(text.contains("\"restorer\": \"GPEN\""))
    }
}
