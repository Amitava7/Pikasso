package com.pikasso.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

/** Similarity colours used everywhere a score is shown. */
object ScoreColors {
    val good = Color(0xFF2E9E5B)
    val warn = Color(0xFFE0A100)
    val bad = Color(0xFFD64545)
    val blurred = Color(0xFF7A7F8A)
}

@Composable
fun PikassoTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val context = LocalContext.current
    // Material You colours from the wallpaper (One UI supports them).
    val scheme = if (dark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
    MaterialTheme(colorScheme = scheme, content = content)
}

@Suppress("unused")
private val fallbackDark = darkColorScheme(primary = Color(0xFF7FB8E8), secondary = Color(0xFFF2C9A0))

@Suppress("unused")
private val fallbackLight = lightColorScheme(primary = Color(0xFF1D5A8A), secondary = Color(0xFF8A5A2A))
