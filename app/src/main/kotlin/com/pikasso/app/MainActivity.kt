package com.pikasso.app

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.pikasso.app.ui.AppRoot
import com.pikasso.app.ui.theme.PikassoTheme
import kotlinx.coroutines.flow.MutableStateFlow

class MainActivity : ComponentActivity() {
    /** Photos received from the share sheet, waiting to be copied into a job. */
    private val shared = MutableStateFlow<List<Uri>>(emptyList())
    /** Screen requested by a notification. */
    private val destination = MutableStateFlow<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null) handle(intent)
        setContent {
            PikassoTheme {
                AppRoot(shared, destination)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handle(intent)
    }

    private fun handle(intent: Intent?) {
        when (intent?.action) {
            Intent.ACTION_SEND -> intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)?.let { shared.value = listOf(it) }
            Intent.ACTION_SEND_MULTIPLE -> intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM, Uri::class.java)?.let { shared.value = it.toList() }
        }
        intent?.getStringExtra(EXTRA_DESTINATION)?.let { destination.value = it }
    }

    companion object {
        const val EXTRA_DESTINATION = "destination"
    }
}
