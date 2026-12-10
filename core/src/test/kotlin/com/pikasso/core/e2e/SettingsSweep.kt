package com.pikasso.core.e2e

import com.pikasso.core.image.IntArrayImage
import com.pikasso.core.ml.CpuSessionFactory
import com.pikasso.core.ml.DirectoryModelLocator
import com.pikasso.core.ml.ModelRegistry
import com.pikasso.core.pipeline.AnonymizeSettings
import com.pikasso.core.pipeline.Anonymizer
import com.pikasso.core.pipeline.PipelineConfig
import com.pikasso.core.pipeline.PipelineFactory
import com.pikasso.core.pipeline.RealismSettings
import com.pikasso.core.restore.RestorerKind
import java.io.File

/**
 * First-attempt similarity (no escalation) for a few setting variants, to see
 * which stage of the pipeline lets the original identity back in.
 *   args: <models dir> <out dir> <image>...
 */
object SettingsSweep {
    @JvmStatic
    fun main(args: Array<String>) {
        val registry = ModelRegistry(DirectoryModelLocator(File(args[0])), CpuSessionFactory(Runtime.getRuntime().availableProcessors()))
        val out = File(args[1]).apply { mkdirs() }
        val anonymizer = Anonymizer(PipelineFactory.build(registry), PipelineConfig(maxEscalations = 0, passThreshold = 2f))
        val base = AnonymizeSettings(keepGenderAge = false)
        val variants = linkedMapOf(
            "default" to base,
            "no-restore" to base.copy(realism = RealismSettings(restorer = RestorerKind.NONE)),
            "gfpgan" to base.copy(realism = RealismSettings(restorer = RestorerKind.GFPGAN)),
            "gpen" to base.copy(realism = RealismSettings(restorer = RestorerKind.GPEN)),
            "fidelity0.3" to base.copy(realism = RealismSettings(fidelity = 0.3f)),
            "mask+0.5" to base.copy(realism = RealismSettings(maskSize = 0.5f)),
            "mask-0.5" to base.copy(realism = RealismSettings(maskSize = -0.5f)),
            "theta90" to base.copy(difference = 90f),
        )
        for (path in args.drop(2)) {
            val img = DesktopImages.read(File(path))
            val photo = anonymizer.prepare(img)
            val line = StringBuilder(File(path).name.take(28).padEnd(28))
            for ((name, s) in variants) {
                val o = IntArrayImage.copyOf(img)
                val r = anonymizer.anonymize(photo, o, s)
                line.append(" | $name ").append(r.faces.filter { !it.skipped }.joinToString(",") { "%.2f".format(it.similarity) })
                if (name == "default" || name == "no-restore") DesktopImages.writeJpeg(DesktopImages.toBuffered(o), File(out, "${File(path).nameWithoutExtension}_$name.jpg"))
            }
            println(line)
        }
        registry.close()
    }
}
