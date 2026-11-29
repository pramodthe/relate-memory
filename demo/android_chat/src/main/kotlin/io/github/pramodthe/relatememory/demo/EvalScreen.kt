package io.github.pramodthe.relatememory.demo

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp

/**
 * The evaluation: scenarios run as real chats, each answer checked, then what
 * was stored. While one runs, the app follows it, so the Chat and Graph tabs
 * show it being built.
 *
 * @param open Show a tab: 0 = Chat, 1 = Graph, 2 = Memory.
 */
@Composable
fun EvalScreen(state: UiState, model: ChatViewModel, modifier: Modifier, open: (Int) -> Unit) {
    val eval = state.eval
    var inspecting by remember { mutableStateOf<TurnTrace?>(null) }
    LazyColumn(modifier.fillMaxSize().padding(horizontal = 12.dp), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            Column(Modifier.padding(vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Memory evaluation", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Each scenario tells the agent a short story in a few chats, then asks questions in new chats. " +
                        "An answer is right if it says what it should (and not what it shouldn't); then the graph is " +
                        "checked for what was stored. Each scenario has its own user, so they never mix.",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                // Which agent answers: relate-memory's own, or one built with Google ADK for Kotlin
                // (the chat uses the same one). Each keeps its own results; memory is the same.
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    val idle = eval.running == null && !state.busy
                    Text("Agent:", style = MaterialTheme.typography.labelMedium)
                    FilterChip(selected = !state.adk, onClick = { model.useAdk(false) }, enabled = idle, label = { Text("Own agent") })
                    FilterChip(selected = state.adk, onClick = { model.useAdk(true) }, enabled = idle, label = { Text("Google ADK") })
                }
                Text(eval.summary, style = MaterialTheme.typography.labelLarge)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    if (eval.running == null) {
                        Button(onClick = { model.runEvaluation(); open(0) }, enabled = state.ready && !state.busy) { Text("Run all") }
                    } else {
                        OutlinedButton(onClick = model::stopEvaluation) { Text("Stop") }
                        Text("Running: ${eval.running}", style = MaterialTheme.typography.labelMedium)
                    }
                    if (state.userId != USER) TextButton(onClick = model::openMyMemory) { Text("Back to my memory") }
                }
                if (eval.running != null) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        }
        items(eval.scenarios, key = { it.name }) { s ->
            ScenarioCard(s, eval.results[s.name], state, model, open) { inspecting = it }
        }
    }
    inspecting?.let { TraceSheet(it) { inspecting = null } }
}

@Composable
private fun ScenarioCard(
    s: Scenario, result: ScenarioResult?, state: UiState, model: ChatViewModel, open: (Int) -> Unit, inspect: (TurnTrace) -> Unit,
) {
    val small = MaterialTheme.typography.labelSmall
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    val running = state.eval.running == s.name
    val showing = state.userId == s.userId
    Card(
        Modifier.fillMaxWidth().padding(vertical = 6.dp),
        colors = if (running) CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer) else CardDefaults.cardColors(),
    ) {
        Column(Modifier.padding(12.dp)) {
            val minutes = result?.minutes?.let { " · ${"%.1f".format(it)} min" } ?: ""
            Text("${s.name} · ${result?.status ?: "not run yet"}$minutes", style = MaterialTheme.typography.titleSmall)
            Text(s.tests, style = small, color = muted)
            for (step in s.setup) {
                val verdict = when (step.feedback) { "up" -> "  → 👍"; "down" -> "  → 👎"; else -> "" }
                val earlier = step.earlier?.let { "  → earlier answer: \"${it.reply}\"" } ?: ""
                Text("› chat ${step.session}: ${step.text}$earlier$verdict", style = small, color = muted)
            }
            for (q in result?.questions.orEmpty()) {
                Text((if (q.passed) "✅ " else "❌ ") + q.text, style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(top = 8.dp))
                Text(withBold(q.answer), style = MaterialTheme.typography.bodySmall, maxLines = 4, overflow = TextOverflow.Ellipsis)
                if (!q.passed) Text(q.problems.joinToString("; "), style = small, color = MaterialTheme.colorScheme.error)
                val detail = listOfNotNull(q.seconds?.let { "${"%.1f".format(it)} s" }, "${q.toolCalls} tool call${if (q.toolCalls == 1) "" else "s"}")
                    .joinToString(" · ")
                if (q.trace != null) {
                    TextButton(onClick = { inspect(q.trace) }, contentPadding = PaddingValues(0.dp)) { Text("🔍 Inspect · $detail", style = small) }
                } else {
                    Text(detail, style = small, color = muted)
                }
            }
            if (result == null || result.questions.isEmpty()) {
                for (q in s.questions) Text("? ${q.text}", style = small, color = muted, modifier = Modifier.padding(top = 2.dp))
            }
            for (c in result?.checks.orEmpty()) {
                val mark = when (c.passed) { true -> "✅"; false -> "❌"; null -> "⏭ skipped (value facts are off):" }
                Text("$mark graph check: ${c.description}", style = small, modifier = Modifier.padding(top = 4.dp))
            }
            Row(Modifier.padding(top = 6.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                TextButton(
                    onClick = { model.runEvaluation(s.name); open(0) },
                    enabled = state.ready && !state.busy && state.eval.running == null,
                ) { Text("Run") }
                TextButton(onClick = { if (!showing) model.openScenario(s.name); open(0) }, enabled = result != null) { Text("Chats") }
                TextButton(onClick = { if (!showing) model.openScenario(s.name); open(1) }, enabled = result != null) { Text("Graph") }
                TextButton(onClick = { if (!showing) model.openScenario(s.name); open(2) }, enabled = result != null) { Text("Memory") }
            }
        }
    }
}

/**
 * "Showing: your memory ▾": whose memory the Graph and Memory tabs show, and a
 * menu to pick another (your own, or a scenario that has been run).
 */
@Composable
fun WhoseMemory(state: UiState, model: ChatViewModel, modifier: Modifier = Modifier) {
    var open by remember { mutableStateOf(false) }
    val runs = state.eval.scenarios.filter { it.name in state.eval.results }
    val current = scenarioOf(state.userId)?.let { "eval · $it" } ?: "your memory"
    Box(modifier) {
        TextButton(onClick = { open = true }, enabled = state.eval.running == null, contentPadding = PaddingValues(horizontal = 4.dp)) {
            Text("Showing: $current ▾", style = MaterialTheme.typography.labelLarge)
        }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            DropdownMenuItem(text = { Text("Your memory") }, onClick = { open = false; model.openMyMemory() })
            for (s in runs) {
                val status = state.eval.results[s.name]?.status.orEmpty()
                DropdownMenuItem(text = { Text("eval · ${s.name}  ($status)") }, onClick = { open = false; model.openScenario(s.name) })
            }
            if (runs.size < state.eval.scenarios.size) {
                DropdownMenuItem(
                    text = { Text("${state.eval.scenarios.size - runs.size} scenarios not run yet: run them in the Eval tab", style = MaterialTheme.typography.bodySmall) },
                    onClick = { open = false }, enabled = false,
                )
            }
        }
    }
}
