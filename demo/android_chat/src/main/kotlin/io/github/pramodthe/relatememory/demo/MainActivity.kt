package io.github.pramodthe.relatememory.demo

import android.app.Activity
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val context = LocalContext.current
            val colors = if (isSystemInDarkTheme()) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
            MaterialTheme(colorScheme = colors) { App() }
        }
    }
}

private val TABS = listOf("💬" to "Chat", "🕸️" to "Graph", "🧠" to "Memory", "🧪" to "Eval")

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun App(model: ChatViewModel = viewModel()) {
    val state by model.state.collectAsStateWithLifecycle()
    var tab by rememberSaveable { mutableIntStateOf(0) }
    // Keep the screen on while the evaluation runs (about 30 minutes), so the phone doesn't pause it.
    val window = (LocalContext.current as Activity).window
    val evaluating = state.eval.running != null
    DisposableEffect(evaluating) {
        if (evaluating) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
    }
    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Relate Memory")
                        // Whose memory is shown: yours, or an evaluation scenario's.
                        val whose = scenarioOf(state.userId)?.let { "eval: $it" } ?: "chat ${state.sessionId.take(8)}"
                        val search = (if (state.onDevice) " · on-device search" else "") + (if (state.adk) " · ADK" else "")
                        Text(
                            "${state.model.substringAfterLast('/')} · $whose$search",
                            style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis,
                        )
                    }
                },
                actions = {
                    when {
                        state.eval.running != null -> TextButton(onClick = { tab = 3 }) { Text("🧪 ${state.eval.running}") }
                        state.userId != USER -> TextButton(onClick = { model.openMyMemory(); tab = 0 }) { Text("My memory") }
                        else -> TextButton(onClick = { model.newChat(); tab = 0 }) { Text("New chat") }
                    }
                },
            )
        },
        bottomBar = {
            NavigationBar {
                TABS.forEachIndexed { i, (icon, label) ->
                    NavigationBarItem(selected = tab == i, onClick = { tab = i }, icon = { Text(icon) }, label = { Text(label) })
                }
            }
        },
    ) { padding ->
        val content = Modifier.padding(padding)
        when (tab) {
            0 -> ChatScreen(state, model, content, padding)
            1 -> GraphScreen(state, model, content)
            2 -> MemoryScreen(state, model, content) { tab = 0 }
            else -> EvalScreen(state, model, content) { tab = it }
        }
    }
}
