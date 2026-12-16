package com.pikasso.core

/**
 * A process-wide diagnostic log. The pipeline writes what it is doing (each
 * stage, each identity candidate with its timings and checks, every model
 * session it opens) and the host decides where it goes: the Android app keeps
 * it in a file the user can export, the desktop test runner prints it.
 * Nothing in it identifies a person: no pixels, no embeddings.
 */
object Diagnostics {

    fun interface Sink {
        fun write(line: String)
    }

    @Volatile private var sinks: List<Sink> = emptyList()

    init {
        if (System.getProperty("pikasso.debug") != null) add { println(it) }
    }

    fun add(sink: Sink) {
        synchronized(this) { sinks = sinks + sink }
    }

    fun remove(sink: Sink) {
        synchronized(this) { sinks = sinks - sink }
    }

    val enabled: Boolean get() = sinks.isNotEmpty()

    fun log(message: () -> String) {
        val s = sinks
        if (s.isEmpty()) return
        val line = runCatching(message).getOrElse { "(log message failed: $it)" }
        for (sink in s) runCatching { sink.write(line) }
    }

    /** Runs [block], logging how long it took under [what]. */
    inline fun <T> timed(what: String, block: () -> T): T {
        val t0 = System.nanoTime()
        try {
            return block()
        } finally {
            val ms = (System.nanoTime() - t0) / 1_000_000
            log { "$what: $ms ms" }
        }
    }
}
