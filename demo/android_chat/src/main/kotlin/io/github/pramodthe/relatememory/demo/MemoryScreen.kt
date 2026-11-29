package io.github.pramodthe.relatememory.demo

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import java.time.format.DateTimeFormatter
import kotlin.math.roundToInt

private val DAY = DateTimeFormatter.ofPattern("yyyy-MM-dd")
private val TIME = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")

/** What memory holds: facts, what used to be true, preferences, how the agent answers, and the chats. */
@Composable
fun MemoryScreen(state: UiState, model: ChatViewModel, modifier: Modifier, openChatTab: () -> Unit) {
    var overview by remember { mutableStateOf(Overview()) }
    var confirm by remember { mutableStateOf<String?>(null) }
    var inspecting by remember { mutableStateOf<TurnTrace?>(null) }
    val scope = rememberCoroutineScope()
    LaunchedEffect(state.version, state.ready) { if (state.ready) overview = model.overview() }

    LazyColumn(modifier.fillMaxSize().padding(horizontal = 16.dp)) {
        item { WhoseMemory(state, model) }
        section("Facts (${overview.facts.size})")
        if (overview.facts.isEmpty()) note("None yet.")
        items(overview.facts) { f ->
            val who = listOfNotNull(
                f.userSupport.takeIf { it > 0 }?.let { "you said ${it}x" },
                f.assistantSupport.takeIf { it > 0 }?.let { "assistant said ${it}x" },
            ).joinToString(", ")
            line("$f", listOfNotNull(who.ifEmpty { null }, f.validFrom?.let { "since ${it.format(DAY)}" }).joinToString(" · "))
        }

        if (overview.ended.isNotEmpty()) {
            section("No longer true (${overview.ended.size})")
            items(overview.ended) { f ->
                val how = if (f.ended == "corrected") "corrected: never true" else "changed"
                line("$f", "$how${f.validUntil?.let { " on ${it.format(DAY)}" } ?: ""}${f.replacedBy?.let { ", now: $it" } ?: ""}")
            }
        }

        section("Preferences")
        if (overview.preferences.isEmpty()) note("None yet.")
        items(overview.preferences) { p ->
            val status = if (p.validUntil == null) "current" else "replaced by: ${p.replacedBy}"
            line("[${p.category}] ${p.preference}" + (p.context?.let { " ($it)" } ?: ""), status)
        }

        section("How the agent answers (reasoning memory)")
        if (overview.tools.isEmpty()) note("No tools used yet.")
        items(overview.tools) { t ->
            line(t.name, "${t.totalCalls} call${if (t.totalCalls == 1L) "" else "s"} · found something ${(t.foundRate * 100).roundToInt()}% · ${t.avgDurationMs.roundToInt()} ms")
        }
        if (overview.mostTouched.isNotEmpty()) note("Most used memories: " + overview.mostTouched.joinToString(", "))
        note("Your verdicts on answers: ${overview.verdicts.first} 👍 · ${overview.verdicts.second} 👎")

        section("Recent traces (tap one to inspect it)")
        if (overview.traces.isEmpty()) note("No answers recorded yet.")
        items(overview.traces) { t ->
            val verdict = when (t.feedback) { "up" -> " · 👍"; "down" -> " · 👎"; else -> "" }
            val status = if (t.success) "${t.stepCount} tool round${if (t.stepCount == 1L) "" else "s"}" else "failed"
            Column(Modifier.fillMaxWidth().clickable { scope.launch { inspecting = model.traceDetails(t) } }.padding(vertical = 6.dp)) {
                Text(t.task, style = MaterialTheme.typography.bodyMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
                Text(listOfNotNull(t.completedAt?.format(TIME), status).joinToString(" · ") + verdict,
                    style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }

        section("Chats")
        items(state.chats) { c ->
            val current = c.sessionId == state.sessionId
            Text(
                (if (current) "▶ " else "") + c.title,
                maxLines = 1, overflow = TextOverflow.Ellipsis,
                fontWeight = if (current) FontWeight.Bold else FontWeight.Normal,
                modifier = Modifier.fillMaxWidth().clickable { model.openChat(c.sessionId); openChatTab() }.padding(vertical = 8.dp),
            )
        }
        item {
            Row(Modifier.padding(vertical = 16.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { confirm = "chat" }) { Text("Delete this chat") }
                OutlinedButton(onClick = { confirm = "all" }) { Text("Forget everything") }
            }
        }
    }

    inspecting?.let { TraceSheet(it) { inspecting = null } }

    confirm?.let { what ->
        AlertDialog(
            onDismissRequest = { confirm = null },
            title = { Text(if (what == "chat") "Delete this chat?" else "Forget everything?") },
            text = {
                Text(
                    if (what == "chat") "Its messages and answer traces are deleted. Facts learned from it stay."
                    else "All chats, facts, preferences and traces of this user are deleted. This can't be undone.",
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    if (what == "chat") model.deleteChat() else model.forgetEverything()
                    confirm = null
                    openChatTab()
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { confirm = null }) { Text("Cancel") } },
        )
    }
}

private fun LazyListScope.section(title: String) = item {
    Text(title, style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(top = 16.dp, bottom = 4.dp))
    HorizontalDivider()
}

private fun LazyListScope.note(text: String) = item { Text(text, style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(vertical = 4.dp)) }

@Composable
private fun line(main: String, detail: String) {
    Text(main, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(top = 6.dp))
    if (detail.isNotEmpty()) Text(detail, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}
