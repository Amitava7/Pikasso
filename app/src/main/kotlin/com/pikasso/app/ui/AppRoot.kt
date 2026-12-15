package com.pikasso.app.ui

import android.net.Uri
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.pikasso.app.graph
import com.pikasso.app.ui.anonymize.AnonymizeScreen
import com.pikasso.app.ui.anonymize.AnonymizeViewModel
import com.pikasso.app.ui.anonymize.ResultViewer
import com.pikasso.app.ui.editor.PresetEditorScreen
import com.pikasso.app.ui.editor.PresetEditorViewModel
import com.pikasso.app.ui.models.ModelsScreen
import com.pikasso.app.ui.presets.PresetsScreen
import com.pikasso.app.ui.settings.SettingsScreen
import kotlinx.coroutines.flow.MutableStateFlow

private data class Tab(val route: String, val label: String, val icon: ImageVector)

private val tabs = listOf(
    Tab("anonymize", "Anonymise", Icons.Filled.Face),
    Tab("presets", "Presets", Icons.Filled.Tune),
    Tab("settings", "Settings", Icons.Filled.Settings),
)

@Composable
fun AppRoot(shared: MutableStateFlow<List<Uri>>, destination: MutableStateFlow<String?>) {
    val g = LocalContext.current.graph
    val nav = rememberNavController()
    val anonymizeVm: AnonymizeViewModel = viewModel()
    val incoming by shared.collectAsState()
    val requested by destination.collectAsState()
    val entry by nav.currentBackStackEntryAsState()
    val route = entry?.destination?.route

    val start = remember {
        when {
            g.models.missingRequired().isNotEmpty() -> "welcome"
            g.presets.presets.value.isEmpty() -> EDITOR_ROUTE
            else -> "anonymize"
        }
    }

    fun goTab(r: String) = nav.navigate(r) {
        popUpTo(nav.graph.findStartDestination().id) { saveState = true }
        launchSingleTop = true
        restoreState = true
    }

    LaunchedEffect(incoming) {
        if (incoming.isNotEmpty()) {
            anonymizeVm.addPhotos(incoming, autoStart = true)
            shared.value = emptyList()
            if (g.models.missingRequired().isEmpty()) goTab("anonymize")
        }
    }
    LaunchedEffect(requested) {
        requested?.let { r ->
            destination.value = null
            if (r == "models") nav.navigate("models") else if (g.models.missingRequired().isEmpty()) goTab(r)
        }
    }

    Scaffold(
        bottomBar = {
            if (tabs.any { it.route == route }) {
                NavigationBar {
                    tabs.forEach { t ->
                        NavigationBarItem(
                            selected = route == t.route,
                            onClick = { goTab(t.route) },
                            icon = { Icon(t.icon, null) },
                            label = { Text(t.label) },
                        )
                    }
                }
            }
        },
    ) { pad ->
        // Only the navigation bar's inset is used here; each screen's own top bar still needs the status bar's.
        val bottom = PaddingValues(bottom = pad.calculateBottomPadding())
        NavHost(nav, start, Modifier.padding(bottom).consumeWindowInsets(bottom)) {
            composable("welcome") {
                ModelsScreen(firstRun = true, onBack = null, onReady = {
                    nav.navigate(if (g.presets.presets.value.isEmpty()) EDITOR else "anonymize") {
                        popUpTo("welcome") { inclusive = true }
                    }
                })
            }
            composable("models") { ModelsScreen(firstRun = false, onBack = { nav.popBackStack() }, onReady = {}) }
            composable("anonymize") {
                AnonymizeScreen(
                    anonymizeVm,
                    onOpen = { b, n -> nav.navigate("viewer/$b/$n") },
                    onNewPreset = { nav.navigate(EDITOR) },
                )
            }
            composable("presets") {
                PresetsScreen(onEdit = { id -> nav.navigate(if (id == null) EDITOR else "editor?presetId=$id") })
            }
            composable(
                EDITOR_ROUTE,
                arguments = listOf(navArgument("presetId") { type = NavType.StringType; nullable = true; defaultValue = null }),
            ) {
                val vm: PresetEditorViewModel = viewModel()
                val canGoBack = nav.previousBackStackEntry != null
                PresetEditorScreen(
                    vm,
                    onBack = if (canGoBack) ({ nav.popBackStack() }) else null,
                    onSaved = {
                        if (canGoBack) nav.popBackStack()
                        else nav.navigate("anonymize") { popUpTo(nav.graph.findStartDestination().id) { inclusive = true } }
                    },
                )
            }
            composable("settings") { SettingsScreen(onModels = { nav.navigate("models") }) }
            composable(
                "viewer/{batchId}/{n}",
                arguments = listOf(navArgument("batchId") { type = NavType.StringType }, navArgument("n") { type = NavType.IntType }),
            ) { e ->
                ResultViewer(e.arguments?.getString("batchId").orEmpty(), e.arguments?.getInt("n") ?: 0, onBack = { nav.popBackStack() })
            }
        }
    }
}

private const val EDITOR = "editor"
private const val EDITOR_ROUTE = "editor?presetId={presetId}"
