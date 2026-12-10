package com.pikasso.core.e2e

import com.pikasso.core.ml.ModelCatalog
import com.pikasso.core.ml.ModelDownloader
import com.pikasso.core.ml.ModelSource
import java.io.File

/**
 * Downloads the models the desktop pipeline uses into one folder, with the
 * same resumable, checksum-verified downloader as the app:
 *   ./gradlew :core:fetchModels -Pmodels=models [-Pall]
 * The same folder can be copied to the phone and loaded with "Load from a folder".
 */
object FetchModels {
    @JvmStatic
    fun main(args: Array<String>) {
        val dir = File(args.getOrElse(0) { "models" })
        val all = args.getOrNull(1) == "all"
        val specs = ModelCatalog.ALL.filter { s ->
            s.source !is ModelSource.Exported && (all || s.required)
        }
        println("Fetching ${specs.size} models into ${dir.absolutePath}")
        var lastPct = -1L
        ModelDownloader(dir).install(specs) { p ->
            val pct = if (p.total > 0) p.done * 100 / p.total else 0
            if (pct != lastPct) {
                lastPct = pct
                println("%3d%%  %s".format(pct, p.label))
            }
        }
        println("Done: " + specs.joinToString { it.fileName })
    }
}
