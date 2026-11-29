package io.github.pramodthe.relatememory.demo

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import io.github.pramodthe.relatememory.agent.Turn
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.memory.StepRecord
import io.github.pramodthe.relatememory.memory.ToolCallRecord
import io.github.pramodthe.relatememory.memory.formatCall

/**
 * Everything about how one answer was made, for the Inspect view.
 *
 * @property steps The tool rounds, in order; empty when the answer came from the prompt alone.
 * @property prompt The system message: the instructions and what memory put in the prompt.
 *     Only known for answers given since the app started (it isn't stored).
 * @property llmCalls How many times the LLM was called (each tool round, then the answer).
 * @property marksKnown Whether each call's "found something" and "led to the answer" are known
 *     (traces read back from the graph keep them only for a chat's own answers).
 */
data class TurnTrace(
    val question: String,
    val reply: String,
    val steps: List<StepRecord>,
    val prompt: String? = null,
    val seconds: Double? = null,
    val traceId: String? = null,
    val update: MemoryUpdate? = null,
    val llmCalls: Int? = null,
    val marksKnown: Boolean = true,
)

/** The trace of a turn the agent just answered. */
fun traceOf(question: String, turn: Turn, seconds: Double?, update: MemoryUpdate? = null) = TurnTrace(
    question = question,
    reply = turn.reply,
    steps = turn.steps,
    prompt = turn.messagesSent.firstOrNull { it.role == "system" }?.content,
    seconds = seconds,
    traceId = turn.traceId,
    update = update,
    llmCalls = turn.messagesSent.count { it.role == "assistant" },
)

/** A full-screen view of one answer's trace: prompt, tool rounds, answer, what memory learned. */
@Composable
fun TraceSheet(trace: TurnTrace, onClose: () -> Unit) {
    Dialog(onDismissRequest = onClose, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.surface) {
            LazyColumn(Modifier.fillMaxSize().padding(horizontal = 16.dp)) {
                item {
                    Row(Modifier.fillMaxWidth().padding(top = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text("How this answer was made", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                        TextButton(onClick = onClose) { Text("Close") }
                    }
                    val calls = trace.steps.sumOf { it.calls.size }
                    val parts = listOfNotNull(
                        trace.seconds?.let { "⏱ ${"%.1f".format(it)} s" },
                        trace.llmCalls?.let { "$it LLM call${if (it == 1) "" else "s"}" },
                        "$calls tool call${if (calls == 1) "" else "s"} in ${trace.steps.size} round${if (trace.steps.size == 1) "" else "s"}",
                        trace.traceId?.let { "trace ${it.take(8)}" },
                    )
                    Text(parts.joinToString(" · "), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                section("Question") { Text(trace.question) }
                section("What memory put in the prompt") { PromptBlock(trace.prompt) }
                section("Tool rounds") {
                    if (trace.steps.isEmpty()) {
                        Text("No tools: answered from the memory in the prompt.", style = MaterialTheme.typography.bodySmall)
                    }
                }
                for (step in trace.steps) {
                    item {
                        Text("Round ${step.stepNumber}", fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 8.dp))
                    }
                    for (call in step.calls) item { CallCard(call, trace.marksKnown) }
                }
                section("Answer") { Text(withBold(trace.reply)) }
                section("What memory learned from this turn") {
                    val update = trace.update
                    if (update == null) {
                        Text("Nothing shown: this answer didn't change memory, or it was given before the app started.",
                            style = MaterialTheme.typography.bodySmall)
                    } else {
                        Learned(update)
                    }
                }
                item { Column(Modifier.padding(bottom = 32.dp)) {} }
            }
        }
    }
}

private fun LazyListScope.section(title: String, content: @Composable () -> Unit) = item {
    Column(Modifier.padding(top = 16.dp)) {
        Text(title, style = MaterialTheme.typography.titleSmall)
        HorizontalDivider(Modifier.padding(vertical = 4.dp))
        content()
    }
}

/** The system prompt, collapsed to its first lines until tapped. */
@Composable
private fun PromptBlock(prompt: String?) {
    if (prompt == null) {
        Text("Not kept: the prompt is only known for answers given since the app started.",
            style = MaterialTheme.typography.bodySmall)
        return
    }
    var open by remember { mutableStateOf(false) }
    val lines = prompt.lines()
    Code(if (open) prompt else lines.take(12).joinToString("\n") + if (lines.size > 12) "\n…" else "")
    if (lines.size > 12) {
        TextButton(onClick = { open = !open }) { Text(if (open) "Show less" else "Show all ${lines.size} lines") }
    }
}

/** One tool call: what was asked, how long it took, what it found, and its result. */
@Composable
private fun CallCard(call: ToolCallRecord, marksKnown: Boolean) {
    var open by remember { mutableStateOf(false) }
    val colors = MaterialTheme.colorScheme
    Column(
        Modifier.fillMaxWidth().padding(top = 6.dp).clip(RoundedCornerShape(8.dp))
            .background(colors.surfaceVariant).clickable { open = !open }.padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Code(formatCall(call), background = false)
        val mark = when {
            call.status == "error" -> "✗ error"
            !marksKnown -> null
            call.useful -> "✓ led to the answer"
            call.found -> "found something"
            else -> "found nothing"
        }
        Text(listOfNotNull("${call.durationMs} ms", mark).joinToString(" · "), style = MaterialTheme.typography.labelSmall)
        if (call.touched.isNotEmpty()) {
            Text("touched: " + call.touched.joinToString(", "), style = MaterialTheme.typography.labelSmall, color = colors.onSurfaceVariant)
        }
        if (call.usedFacts.isNotEmpty()) {
            Text("facts used: ${call.usedFacts.size}", style = MaterialTheme.typography.labelSmall, color = colors.onSurfaceVariant)
        }
        val result = call.result.trim()
        Code(if (open || result.length <= 300) result else result.take(300) + " … (tap for all)", background = false)
    }
}

@Composable
private fun Code(text: String, background: Boolean = true) {
    val modifier = if (background) {
        Modifier.fillMaxWidth().clip(RoundedCornerShape(6.dp)).background(MaterialTheme.colorScheme.surfaceVariant).padding(8.dp)
    } else {
        Modifier
    }
    Text(text, fontFamily = FontFamily.Monospace, fontSize = 11.sp, lineHeight = 14.sp, modifier = modifier)
}
