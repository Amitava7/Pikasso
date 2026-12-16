package com.pikasso.app

import android.app.Application
import android.content.ComponentCallbacks2
import android.content.Context
import com.pikasso.app.data.AppSettings
import com.pikasso.app.data.PresetStore
import com.pikasso.app.engine.Engine
import com.pikasso.app.engine.RunLog
import com.pikasso.app.ui.editor.EditorSession
import com.pikasso.app.models.ModelStore
import com.pikasso.app.work.BatchStore
import com.pikasso.app.work.Notifications
import java.io.File

class PikassoApp : Application() {
    lateinit var graph: AppGraph
        private set

    override fun onCreate() {
        super.onCreate()
        Engine.disableOrtTelemetry()
        graph = AppGraph(this)
        graph.log.start()
        // A crash on any thread lands in the log too, so an exported log shows it.
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            runCatching { graph.log.write("CRASH on ${t.name}: ${e.stackTraceToString().take(6000)}") }
            previous?.uncaughtException(t, e)
        }
        Notifications.createChannels(this)
        graph.batches.deleteExpired()
    }

    @Deprecated("Deprecated in Java")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // Models take gigabytes; hand them back when the app is in the background and idle.
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            graph.log.write("memory trim level $level: releasing models if idle; ${graph.log.memory()}")
            graph.engine.releaseIfIdle()
        }
    }
}

/** The app's singletons. Small enough that a hand-written graph beats a DI framework. */
class AppGraph(val app: Application) {
    val settings = AppSettings(app)
    val presets = PresetStore(File(app.filesDir, "presets"))
    val models = ModelStore(app, settings)
    val engine = Engine(app, models, settings)
    val batches = BatchStore(File(app.filesDir, "batches"))
    /** The diagnostic log the user can export from Settings or the setup screen. */
    val log = RunLog(app)
    /** The setup screen's photo and preview, kept across configuration changes. */
    val editor = EditorSession(app)
    /** Shared and picked photos are copied here first, so batch jobs never depend on a temporary URI grant. */
    val inbox = File(app.filesDir, "inbox")
}

val Context.graph: AppGraph get() = (applicationContext as PikassoApp).graph
