package io.github.pramodthe.relatememory.demo

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.memory.StepRecord
import io.github.pramodthe.relatememory.memory.formatCall

@Composable
fun ChatScreen(state: UiState, model: ChatViewModel, modifier: Modifier, padding: PaddingValues) {
    val list = rememberLazyListState()
    LaunchedEffect(state.items.size) { if (state.items.isNotEmpty()) list.animateScrollToItem(state.items.size - 1) }
    Column(modifier.fillMaxSize().consumeWindowInsets(padding).imePadding()) {
        state.error?.let {
            Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(12.dp))
        }
        if (!state.ready && state.error == null) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
        } else if (state.items.isEmpty()) {
            Box(Modifier.weight(1f).fillMaxWidth().padding(24.dp), contentAlignment = Alignment.Center) {
                Text(
                    "Tell me about yourself, e.g. \"My sister Anna recommended Hotel Granvia in Kyoto.\" " +
                        "Then start a new chat and ask about it: memory carries over.",
                    style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        } else {
            LazyColumn(
                Modifier.weight(1f).fillMaxWidth(), state = list,
                contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(state.items, key = { it.message.id + it.message.position }) { item -> ChatBubble(item, model) }
                if (state.busy) item { Text("Thinking…", style = MaterialTheme.typography.labelMedium) }
            }
        }
        if (state.eval.running != null) {
            Text("🧪 The evaluation is typing in this chat (${state.eval.running}). Stop it in the Eval tab.",
                style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp))
        }
        InputRow(enabled = state.ready && !state.busy && state.eval.running == null, onSend = model::send)
    }
}

@Composable
private fun InputRow(enabled: Boolean, onSend: (String) -> Unit) {
    var text by rememberSaveable { mutableStateOf("") }
    Row(Modifier.fillMaxWidth().padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(
            value = text, onValueChange = { text = it }, modifier = Modifier.weight(1f),
            placeholder = { Text("Type a message") }, maxLines = 4,
        )
        Spacer(Modifier.size(8.dp))
        Button(onClick = { onSend(text.trim()); text = "" }, enabled = enabled && text.isNotBlank()) { Text("Send") }
    }
}

@Composable
private fun ChatBubble(item: ChatItem, model: ChatViewModel) {
    val mine = item.message.role == "user"
    val colors = MaterialTheme.colorScheme
    Column(Modifier.fillMaxWidth(), horizontalAlignment = if (mine) Alignment.End else Alignment.Start) {
        Text(
            withBold(item.message.content),
            modifier = Modifier.widthIn(max = 320.dp).clip(RoundedCornerShape(16.dp))
                .background(if (mine) colors.primaryContainer else colors.surfaceVariant).padding(12.dp),
            color = if (mine) colors.onPrimaryContainer else colors.onSurfaceVariant,
        )
        if (!mine) {
            item.check?.let { EvalMark(it) }
            item.seconds?.let {
                Text("⏱ answered in ${"%.1f".format(it)} s", style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
            }
            Steps(item.steps)
            var inspecting by remember { mutableStateOf(false) }
            TextButton(onClick = { inspecting = true }, contentPadding = PaddingValues(0.dp)) {
                Text("🔍 Inspect: prompt, tool calls, trace", style = MaterialTheme.typography.labelMedium)
            }
            if (inspecting) TraceSheet(item.inspect()) { inspecting = false }
            if (item.learning) Text("🧠 Learning from this turn…", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
            item.update?.let { Learned(it) }
            if (item.traceId != null) Verdict(item, model)
        }
    }
}

/** An evaluation question's answer: right, or what was wrong with it. */
@Composable
private fun EvalMark(check: QuestionResult) {
    val colors = MaterialTheme.colorScheme
    Text(
        if (check.passed) "✅ evaluation: right answer" else "❌ evaluation: ${check.problems.joinToString("; ")}",
        style = MaterialTheme.typography.labelMedium, color = if (check.passed) colors.primary else colors.error,
        modifier = Modifier.padding(top = 4.dp).widthIn(max = 320.dp),
    )
}

/** "🔧 How this was answered": the tool rounds, each call with the start of what it found. */
@Composable
private fun Steps(steps: List<StepRecord>) {
    var open by remember { mutableStateOf(false) }
    val calls = steps.flatMap { it.calls }
    val small = MaterialTheme.typography.labelSmall
    if (calls.isEmpty()) {
        Text("Answered from the prompt's memory (no tools)", style = small, modifier = Modifier.padding(top = 4.dp))
        return
    }
    val rounds = steps.size
    Text(
        "🔧 How this was answered: ${calls.size} tool call${if (calls.size > 1) "s" else ""} in $rounds round${if (rounds > 1) "s" else ""} ${if (open) "▲" else "▼"}",
        style = small, color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(top = 4.dp).clickable { open = !open },
    )
    if (open) {
        Column(Modifier.padding(start = 8.dp, top = 2.dp)) {
            for (step in steps) for (call in step.calls) {
                val mark = when { call.useful -> "✓ led to the answer"; call.found -> "found something"; else -> "found nothing" }
                Text("${step.stepNumber}. ${formatCall(call)}  ($mark)", style = small)
                Text("    " + call.result.replace('\n', ' ').take(160), style = small, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

/** What long-term memory learned from the turn, as in the Streamlit app. */
@Composable
internal fun Learned(update: MemoryUpdate) {
    val small = MaterialTheme.typography.labelSmall
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    Column(Modifier.padding(top = 2.dp)) {
        if (update.relations.isNotEmpty()) Text("🧠 Facts: " + update.relations.joinToString(" · ") { "$it" }, style = small, color = muted)
        for (end in update.endedFacts) {
            val how = if (end.correction) "corrected" else "changed"
            Row {
                Text("🧠 Fact $how: ", style = small, color = muted)
                Text("${end.fact}", style = small, color = muted, textDecoration = TextDecoration.LineThrough)
                end.replacedBy?.let { Text(" → $it", style = small, color = muted) }
            }
        }
        for (change in update.preferenceChanges) {
            val text = when (change.action) {
                "replaced" -> "Preference changed: ${change.replaced?.preference} → ${change.preference.preference}"
                "duplicate" -> "Preference already known: ${change.preference.preference}"
                else -> "Preference saved: ${change.preference.preference}"
            }
            Text("🧠 $text", style = small, color = muted)
        }
        for (match in update.entityMatches) {
            val text = if (match.action == "merged") "Merged: ${match.other} → ${match.kept}"
            else "Maybe the same: ${match.kept} ~ ${match.other} (answer it in the Memory tab)"
            Text("🧠 $text (shared: ${match.shared.joinToString(", ")})", style = small, color = muted)
        }
        if (update.dropped.isNotEmpty()) Text("Not stored (not in the ontology): " + update.dropped.joinToString(" · "), style = small, color = muted)
        if (update.unsupported.isNotEmpty()) Text("Not stored (no words in the message say it): " + update.unsupported.joinToString(" · "), style = small, color = muted)
        if (update.errors.isNotEmpty()) Text("Not learned: " + update.errors.joinToString("; "), style = small, color = MaterialTheme.colorScheme.error)
    }
}

/** 👍 / 👎 on an answer; after 👎, the stored facts the answer relied on. */
@Composable
private fun Verdict(item: ChatItem, model: ChatViewModel) {
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(top = 2.dp)) {
        for ((verdict, label) in listOf("up" to "👍", "down" to "👎")) {
            if (item.feedback == verdict) {
                Button(onClick = { model.feedback(item, verdict) }) { Text(label) }
            } else {
                FilledTonalButton(onClick = { model.feedback(item, verdict) }) { Text(label) }
            }
        }
    }
    if (item.feedback == "down") {
        val small = MaterialTheme.typography.labelSmall
        val used = item.factsUsed.orEmpty()
        Text(
            if (used.isEmpty()) {
                "Its tools used no stored facts. Say in the chat what was wrong, and it will be corrected."
            } else {
                "This answer relied on: " + used.joinToString(", ") { (f, current) -> if (current) f else "$f (no longer true)" } +
                    ". If one is wrong, correct it in the chat. This answer won't be reused for similar questions."
            },
            style = small, modifier = Modifier.widthIn(max = 320.dp),
        )
    }
}

/** Show the LLM's **bold** as bold text instead of asterisks (the only markdown it uses much). */
internal fun withBold(text: String): AnnotatedString = buildAnnotatedString {
    val parts = text.split("**")
    // An odd number of "**" leaves the last one unclosed: show it as written.
    val closed = if (parts.size % 2 == 1) parts.size else parts.size - 1
    parts.forEachIndexed { i, part ->
        when {
            i >= closed -> append("**$part")
            i % 2 == 1 -> withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(part) }
            else -> append(part)
        }
    }
}
