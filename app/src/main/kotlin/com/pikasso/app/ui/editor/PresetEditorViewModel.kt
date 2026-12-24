package com.pikasso.app.ui.editor

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.SavedStateHandle
import com.pikasso.app.graph
import com.pikasso.core.pipeline.AnonymizeSettings
import kotlinx.coroutines.flow.StateFlow

/**
 * The setup screen's view model: a thin front for the app-wide
 * [EditorSession], which holds the photo and the running preview so they
 * survive rotation and any other configuration change.
 */
class PresetEditorViewModel(app: Application, handle: SavedStateHandle) : AndroidViewModel(app) {
    private val session = app.graph.editor

    init {
        session.open(handle["presetId"])
    }

    val state: StateFlow<EditorState> = session.state

    fun pickPhoto(uri: Uri) = session.pickPhoto(uri)
    fun change(next: (AnonymizeSettings) -> AnonymizeSettings) = session.change(next)
    fun anotherFace() = session.anotherFace()
    fun pickedLook() = session.pickedLook()
    fun unlock() = session.unlock()
    fun start() = session.start()
    fun stop() = session.stop()
    fun save(name: String) = session.save(name)
    fun consumeSaved() = session.consumeSaved()
}
