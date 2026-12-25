package com.pikasso.core.e2e

import com.pikasso.core.identity.Embeddings
import com.pikasso.core.image.IntArrayImage
import com.pikasso.core.image.writeRegion
import com.pikasso.core.ml.CpuSessionFactory
import com.pikasso.core.ml.DirectoryModelLocator
import com.pikasso.core.ml.ModelRegistry
import com.pikasso.core.pipeline.AnonymizeSettings
import com.pikasso.core.pipeline.Anonymizer
import com.pikasso.core.pipeline.FaceSelection
import com.pikasso.core.pipeline.IdentityMode
import com.pikasso.core.pipeline.PipelineFactory
import com.pikasso.core.verify.Verdict
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import kotlin.math.max
import kotlin.math.min
import kotlin.system.exitProcess

@Serializable
data class TestEntry(
    val file: String,
    val category: String,
    val source: String = "",
    val licence: String = "",
    val author: String = "",
    val note: String = "",
)

@Serializable
data class TestManifest(val images: List<TestEntry>)

@Serializable
data class FaceRow(
    val image: String,
    val category: String,
    val face: Int,
    val sizePx: Int,
    val yaw: Float,
    val pitch: Float,
    val roll: Float,
    val renderer: String,
    val similarity: Float,
    val verdict: String,
    val redetected: Boolean,
    val attempts: Int,
    val blurred: Boolean,
    val genderBefore: String?,
    val ageBefore: Float?,
    val genderAfter: String?,
    val ageAfter: Float?,
    /** The gender the pipeline decided the face has (and must keep). */
    val gender: String? = null,
    val genderCertain: Boolean? = null,
    /** The classifier's male probability before and after. */
    val maleBefore: Float? = null,
    val maleAfter: Float? = null,
    val genderKept: Boolean? = null,
    val beard: Boolean? = null,
    val beardScore: Float? = null,
    val beardRestored: Boolean = false,
    /** Facial-hair change from the original to the result, 0 = the same (aligned faces only). */
    val beardChange: Float? = null,
    val glasses: Boolean? = null,
    val blurReason: String? = null,
)

/**
 * Runs the full pipeline over the test set on the desktop and checks the
 * quality bar: every detected face ends below 0.30 similarity or is blurred
 * and flagged. Writes anonymised images, side-by-side comparisons, 100% face
 * crops and a report to testset/out.
 */
object TestSetRunner {
    @JvmStatic
    fun main(args: Array<String>) {
        val models = File(args.getOrElse(0) { "models" }).absoluteFile
        val testset = File(args.getOrElse(1) { "testset" }).absoluteFile
        val only = args.getOrElse(2) { "" }
        val manifestFile = File(testset, "manifest.json")
        val manifest = if (manifestFile.isFile) Json { ignoreUnknownKeys = true }.decodeFromString(TestManifest.serializer(), manifestFile.readText())
        else TestManifest(File(testset, "images").listFiles()!!.filter { it.extension.lowercase() in setOf("jpg", "jpeg", "png") }.sorted().map { TestEntry(it.name, "uncategorised") })
        val out = File(testset, "out").apply { mkdirs() }
        val registry = ModelRegistry(DirectoryModelLocator(models), CpuSessionFactory(Runtime.getRuntime().availableProcessors()))
        // -Dpikasso.pass=0.5 -Dpikasso.target=0.45 try looser thresholds.
        val defaults = com.pikasso.core.pipeline.PipelineConfig()
        val anonymizer = Anonymizer(
            PipelineFactory.build(registry),
            defaults.copy(
                passThreshold = System.getProperty("pikasso.pass")?.toFloatOrNull() ?: defaults.passThreshold,
                targetSimilarity = System.getProperty("pikasso.target")?.toFloatOrNull() ?: defaults.targetSimilarity,
            ),
        )
        val rows = ArrayList<FaceRow>()
        // -Dpikasso.difference=70 tries another "How different" angle.
        // -Dpikasso.change=LIGHT tries another change level.
        // -Dpikasso.picked=true runs the app's starting look; -Dpikasso.texture=0 turns skin texture off.
        val picked = System.getProperty("pikasso.picked").toBoolean()
        val base = if (picked) AnonymizeSettings.pickedLook() else AnonymizeSettings(
            difference = System.getProperty("pikasso.difference")?.toFloatOrNull() ?: 80f,
            change = System.getProperty("pikasso.change")?.let { com.pikasso.core.pipeline.ChangeLevel.valueOf(it) } ?: com.pikasso.core.pipeline.ChangeLevel.STRONG,
        )
        val settings = base.copy(realism = base.realism.copy(skinTexture = System.getProperty("pikasso.texture")?.toFloatOrNull() ?: base.realism.skinTexture))
        // Comma-separated categories or file-name fragments; empty runs everything.
        val filters = only.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        val entries = manifest.images.filter { e -> filters.isEmpty() || filters.any { e.file.contains(it) || e.category == it } }
        var failures = 0
        val t0 = System.currentTimeMillis()
        for (e in entries) {
            val f = File(testset, "images/${e.file}")
            if (!f.isFile) { println("missing ${e.file}"); continue }
            val img = DesktopImages.read(f)
            val started = System.currentTimeMillis()
            val photo = anonymizer.prepare(img)
            val output = IntArrayImage.copyOf(img)
            // -Dpikasso.preset=file.json runs a saved preset; -Dpikasso.save=file.json writes one from this photo.
            val preset = System.getProperty("pikasso.preset")?.let { com.pikasso.core.pipeline.PresetCodec.decodeAll(File(it).readText()).first() }
            // -Dpikasso.restorer=GPEN -Dpikasso.strength=1 -Dpikasso.fidelity=0.5 try other restoring.
            val used = (preset?.settings ?: settings).let { u ->
                val r = u.realism
                u.copy(
                    realism = r.copy(
                        restorer = System.getProperty("pikasso.restorer")?.let { com.pikasso.core.restore.RestorerKind.valueOf(it) } ?: r.restorer,
                        restoreStrength = System.getProperty("pikasso.strength")?.toFloatOrNull() ?: r.restoreStrength,
                        fineDetail = System.getProperty("pikasso.fine")?.toFloatOrNull() ?: r.fineDetail,
                        fidelity = System.getProperty("pikasso.fidelity")?.toFloatOrNull() ?: r.fidelity,
                        skinTexture = System.getProperty("pikasso.texture")?.toFloatOrNull() ?: r.skinTexture,
                    ),
                )
            }
            val result = anonymizer.anonymize(photo, output, used, preset?.lockedEmbedding, owner = preset?.ownerEmbedding)
            System.getProperty("pikasso.save")?.let { path ->
                val main = photo.faces.maxBy { it.box.area }
                val thumb = java.io.ByteArrayOutputStream()
                javax.imageio.ImageIO.write(DesktopImages.toBuffered(IntArrayImage(256, 256).also { t -> t.writeRegion(Anonymizer.faceThumbnail(output, main), 0, 0) }), "png", thumb)
                File(path).writeText(
                    com.pikasso.core.pipeline.PresetCodec.encode(
                        com.pikasso.core.pipeline.Preset(
                            id = "my-face", name = "My face", createdAt = System.currentTimeMillis(), settings = settings,
                            lockedEmbedding = result.lockedTarget, thumbnailPng = java.util.Base64.getEncoder().encodeToString(thumb.toByteArray()),
                            ownerEmbedding = main.embedding,
                        ),
                    ),
                )
            }
            val ms = System.currentTimeMillis() - started
            val base = f.nameWithoutExtension
            DesktopImages.writeJpeg(DesktopImages.toBuffered(output), File(out, "${base}_anon.jpg"))
            writeComparison(img, output, result.faces.map { it.box to label(it.similarity, it.blurred) }, File(out, "${base}_compare.jpg"))
            for (o in result.faces) {
                writeFaceCrop(img, output, o.box, File(out, "${base}_face${o.index}.png"))
                val row = FaceRow(
                    e.file, e.category, o.index, o.box.size.toInt(), o.pose.yaw, o.pose.pitch, o.pose.roll,
                    o.renderer, o.similarity, o.verdict.label, o.redetected, o.attempts, o.blurred,
                    o.original?.gender?.name, o.original?.age, o.rendered?.gender?.name, o.rendered?.age,
                    gender = o.traits?.let { if (it.male) "MALE" else "FEMALE" }, genderCertain = o.traits?.genderCertain,
                    maleBefore = o.traits?.maleProbability, maleAfter = o.rendered?.maleProbability, genderKept = o.genderKept,
                    beard = o.traits?.beard, beardScore = o.traits?.beardScore, beardRestored = o.beardRestored,
                    beardChange = o.beardChange, glasses = o.traits?.glasses, blurReason = o.blurReason?.name,
                )
                rows += row
                val ok = o.blurred || o.similarity < anonymizer.config.passThreshold
                if (!ok) failures++
            }
            println(
                "%-44s %-10s faces=%d  %5.1fs  %s".format(
                    e.file.take(44), e.category, result.faces.size, ms / 1000.0,
                    result.faces.joinToString(" ") {
                        "[%s %s sim=%.2f%s%s%s]".format(
                            it.renderer, it.pose, it.similarity, if (it.attempts > 1) " x${it.attempts}" else "",
                            if (it.blurred) " BLUR(${it.blurReason})" else "", traitsLabel(it),
                        )
                    },
                ),
            )
        }
        val consistency = lockedConsistency(anonymizer, entries, testset)
        writeReport(out, rows, consistency, failures, (System.currentTimeMillis() - t0) / 1000.0)
        registry.close()
        println("faces=${rows.size} failures=$failures blurred=${rows.count { it.blurred }}")
        if (failures > 0) exitProcess(1)
    }

    private fun traitsLabel(o: com.pikasso.core.pipeline.FaceOutcome): String {
        val t = o.traits ?: return ""
        val sb = StringBuilder(" ")
        sb.append(if (t.male) "M" else "F")
        if (o.genderKept == false) sb.append("->CHANGED")
        if (t.beard) sb.append(" beard").append(if (o.beardRestored) "(restored)" else "")
        o.beardChange?.let { sb.append(" hair%+.2f".format(it)) }
        if (t.glasses) sb.append(" glasses")
        return sb.toString()
    }

    private fun label(sim: Float, blurred: Boolean) = if (blurred) "BLURRED %.2f".format(sim) else "%.2f %s".format(sim, Verdict.of(sim).label)

    /**
     * Locks the identity from the first frontal photo, applies it to the main
     * face of every other photo and measures how close each result is to the
     * locked identity and to each other.
     */
    private fun lockedConsistency(anonymizer: Anonymizer, entries: List<TestEntry>, testset: File): String {
        val setup = entries.firstOrNull { it.category == "frontal" } ?: return "no frontal photo in the set"
        val setupImg = DesktopImages.read(File(testset, "images/${setup.file}"))
        val lockSettings = AnonymizeSettings(identityMode = IdentityMode.SAME_FAKE, faces = FaceSelection.LARGEST)
        val (_, setupResult) = anonymizer.process(setupImg, lockSettings)
        val locked = setupResult.lockedTarget ?: return "no face in the setup photo"
        val sb = StringBuilder("Locked identity from ${setup.file}\n\n| photo | category | yaw | similarity to locked fake | to original |\n| --- | --- | --- | --- | --- |\n")
        val outputs = ArrayList<FloatArray>()
        for (e in entries.filter { it != setup && it.category in setOf("frontal", "threeq", "profile", "up", "down", "glasses", "beard", "roll") }.take(10)) {
            val img = DesktopImages.read(File(testset, "images/${e.file}"))
            val photo = anonymizer.prepare(img)
            val main = photo.faces.maxByOrNull { it.box.area } ?: continue
            val out = IntArrayImage.copyOf(img)
            val r = anonymizer.anonymize(photo, out, lockSettings, locked)
            val o = r.faces.first { it.index == main.index }
            if (o.blurred) {
                sb.append("| ${e.file} | ${e.category} | %.0f | blurred | %.2f |\n".format(main.pose.yaw, o.similarity))
                continue
            }
            val emb = anonymizer.models.embedder.embed(out, main.keypoints)
            outputs += emb
            sb.append("| ${e.file} | ${e.category} | %.0f | %.2f | %.2f |\n".format(main.pose.yaw, Embeddings.dot(emb, locked), o.similarity))
            DesktopImages.writeJpeg(DesktopImages.toBuffered(out), File(testset, "out/locked_${File(e.file).nameWithoutExtension}.jpg"))
        }
        var sum = 0.0; var n = 0
        for (i in outputs.indices) for (j in i + 1 until outputs.size) { sum += Embeddings.dot(outputs[i], outputs[j]); n++ }
        if (n > 0) sb.append("\nMean pairwise similarity between the rendered fakes: %.2f over %d pairs\n".format(sum / n, n))
        return sb.toString()
    }

    private fun writeReport(out: File, rows: List<FaceRow>, consistency: String, failures: Int, seconds: Double) {
        File(out, "report.json").writeText(Json { prettyPrint = true }.encodeToString(kotlinx.serialization.builtins.ListSerializer(FaceRow.serializer()), rows))
        val sb = StringBuilder("# Test set report\n\n")
        sb.append("Faces: ${rows.size}, failures: $failures, blurred and flagged: ${rows.count { it.blurred }}, time: %.0f s\n\n".format(seconds))
        val rendered = rows.filter { !it.blurred }
        val bearded = rendered.filter { it.beard == true }
        sb.append("Gender kept: ${rendered.count { it.genderKept == true }} of ${rendered.count { it.genderKept != null }} rendered faces. ")
        sb.append("Beards: ${bearded.size} rendered faces with a beard, ${bearded.count { it.beardRestored }} with the original beard put back")
        bearded.mapNotNull { it.beardChange }.takeIf { it.isNotEmpty() }?.let { sb.append(", facial-hair change at most %.2f".format(it.max())) }
        sb.append(". Glasses: ${rendered.count { it.glasses == true }} rendered faces with glasses, frames kept from the original.\n\n")
        sb.append("| image | category | face | px | yaw | pitch | roll | renderer | similarity | verdict | tries | blurred | gender/age before | after | beard | glasses |\n")
        sb.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for (r in rows) {
            val beard = when {
                r.beard != true -> ""
                r.beardRestored -> "kept (restored)"
                else -> "kept"
            } + (r.beardChange?.let { " %+.2f".format(it) } ?: "")
            sb.append(
                "| ${r.image} | ${r.category} | ${r.face} | ${r.sizePx} | %.0f | %.0f | %.0f | ${r.renderer} | %.3f | ${r.verdict} | ${r.attempts} | %s | %s %s | %s %s%s | %s | %s |\n".format(
                    r.yaw, r.pitch, r.roll, r.similarity, if (r.blurred) "yes (${r.blurReason?.lowercase()?.replace('_', ' ')})" else "",
                    r.gender ?: r.genderBefore ?: "", r.ageBefore?.let { "%.0f".format(it) } ?: "",
                    r.genderAfter ?: "", r.ageAfter?.let { "%.0f".format(it) } ?: "", if (r.genderKept == false) " (changed)" else "",
                    beard, if (r.glasses == true) "frames kept" else "",
                ),
            )
        }
        sb.append("\n## Same fake person across photos\n\n").append(consistency)
        File(out, "report.md").writeText(sb.toString())
    }

    private fun writeComparison(before: IntArrayImage, after: IntArrayImage, boxes: List<Pair<com.pikasso.core.geometry.Box, String>>, file: File) {
        val scale = min(1.0, 1100.0 / max(before.width, before.height))
        val w = (before.width * scale).toInt()
        val h = (before.height * scale).toInt()
        val canvas = BufferedImage(w * 2 + 8, h, BufferedImage.TYPE_INT_RGB)
        val g = canvas.createGraphics()
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC)
        g.drawImage(DesktopImages.toBuffered(before), 0, 0, w, h, null)
        g.drawImage(DesktopImages.toBuffered(after), w + 8, 0, w, h, null)
        g.font = Font(Font.SANS_SERIF, Font.BOLD, 14)
        g.stroke = BasicStroke(2f)
        for ((b, text) in boxes) {
            g.color = if (text.startsWith("BLUR")) Color.ORANGE else Color(0x2FBF71)
            val x = (w + 8 + b.x1 * scale).toInt()
            val y = (b.y1 * scale).toInt()
            g.drawRect(x, y, (b.width * scale).toInt(), (b.height * scale).toInt())
            g.drawString(text, x, max(14, y - 4))
        }
        g.dispose()
        DesktopImages.writeJpeg(canvas, file, 0.9f)
    }

    /** Before and after of one face at 100% zoom (2x the face box), for seam and colour checks. */
    private fun writeFaceCrop(before: IntArrayImage, after: IntArrayImage, b: com.pikasso.core.geometry.Box, file: File) {
        val s = (b.size * 2f).toInt().coerceAtLeast(64).coerceAtMost(900)
        val x0 = (b.cx - s / 2f).toInt().coerceIn(0, max(0, before.width - s))
        val y0 = (b.cy - s / 2f).toInt().coerceIn(0, max(0, before.height - s))
        val cw = min(s, before.width - x0)
        val ch = min(s, before.height - y0)
        val canvas = BufferedImage(cw * 2 + 4, ch, BufferedImage.TYPE_INT_RGB)
        canvas.setRGB(0, 0, cw, ch, crop(before, x0, y0, cw, ch), 0, cw)
        canvas.setRGB(cw + 4, 0, cw, ch, crop(after, x0, y0, cw, ch), 0, cw)
        DesktopImages.writePng(canvas, file)
    }

    private fun crop(img: IntArrayImage, x: Int, y: Int, w: Int, h: Int): IntArray {
        val px = IntArray(w * h)
        img.getPixels(px, 0, w, x, y, w, h)
        return px
    }
}
