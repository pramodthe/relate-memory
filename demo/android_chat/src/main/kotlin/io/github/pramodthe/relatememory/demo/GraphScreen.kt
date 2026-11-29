package io.github.pramodthe.relatememory.demo

import android.annotation.SuppressLint
import android.view.ViewGroup
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView

/*
 * The Graph tab: relate-memory's memory graph viewer (Memory.graphHtml), the same
 * page the Python package draws, in a WebView. Tap a person, place or arrow to
 * see what memory knows and the words it came from; step the timeline back to
 * see memory after an earlier chat; Answers shows the agent's answers and your 👍/👎.
 */

@Composable
fun GraphScreen(state: UiState, model: ChatViewModel, modifier: Modifier) {
    val dark = isSystemInDarkTheme()
    var page by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(state.version, state.ready, state.userId, dark) {
        if (state.ready) page = model.graphHtml(dark)
    }
    Column(modifier.fillMaxSize()) {
        WhoseMemory(state, model, Modifier.padding(horizontal = 8.dp))
        val html = page
        if (html == null) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) { Text("Loading…") }
        } else {
            MemoryGraphView(html, Modifier.weight(1f).fillMaxWidth())
        }
    }
}

/** A WebView showing one viewer page; it loads a new page only when the memory changed. */
@SuppressLint("SetJavaScriptEnabled") // the page is the library's own, with this app's memory in it
@Composable
private fun MemoryGraphView(html: String, modifier: Modifier) {
    AndroidView(
        factory = { context ->
            WebView(context).apply {
                // A WebView whose height is "wrap content" (Compose's default) sizes the page to its
                // content, so the page's full-height layout would collapse to nothing.
                layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                settings.javaScriptEnabled = true
                setBackgroundColor(android.graphics.Color.TRANSPARENT)
                // The page needs nothing from the network: no link leaves it.
                webViewClient = object : WebViewClient() {
                    override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest) = true
                }
            }
        },
        update = { web ->
            if (web.tag != html) {
                web.tag = html
                web.loadDataWithBaseURL(null, html, "text/html", "utf-8", null)
            }
        },
        onRelease = { it.destroy() },
        modifier = modifier,
    )
}
