package io.github.pramodthe.relatememory.demo

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.pramodthe.relatememory.memory.KnowledgeGraph
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * A circle on screen: an entity, a preference, you, or an answer (with [detail]:
 * its question, answer and verdict, shown when tapped).
 */
data class ViewNode(
    val id: String, val caption: String, val kind: String, val ended: Boolean = false, val detail: List<String> = emptyList(),
)

/** A line on screen: a fact between two entities ("RECOMMENDED"), or a link to a preference. */
data class ViewEdge(val from: String, val to: String, val label: String, val ended: Boolean = false)

data class ViewGraph(val nodes: List<ViewNode>, val edges: List<ViewEdge>)

/**
 * Turn the stored graph into what the screen draws.
 *
 * Stored, a fact is a node of its own: (subject)-[:SUBJECT_OF]->(:Fact)-[:OBJECT]->(object).
 * On a phone that is too busy, so each fact becomes one labelled line from
 * its subject to its object. Preferences hang off the "user" entity (or the
 * User node if there is none). An answer (reasoning trace) is one circle
 * linked to the entities its tool calls looked up (its tool rounds are left out).
 */
fun toView(graph: KnowledgeGraph): ViewGraph {
    val byId = graph.nodes.associateBy { it.id }
    val userEntity = graph.nodes.firstOrNull { "Entity" in it.labels && it.properties["key"] == "user" }
    fun resolve(id: String): String = if (byId[id]?.labels?.contains("User") == true && userEntity != null) userEntity.id else id

    val nodes = linkedMapOf<String, ViewNode>()
    for (n in graph.nodes) {
        when {
            "Entity" in n.labels -> nodes[n.id] = ViewNode(n.id, if (n.id == userEntity?.id) "you" else n.caption, n.properties["type"]?.toString() ?: "OBJECT")
            "Preference" in n.labels -> nodes[n.id] = ViewNode(n.id, n.caption, "PREFERENCE", n.ended)
            "User" in n.labels && userEntity == null -> nodes[n.id] = ViewNode(n.id, "you", "PERSON")
            "ReasoningTrace" in n.labels -> {
                val feedback = n.properties["feedback"]?.toString()
                val task = n.properties["task"]?.toString().orEmpty()
                nodes[n.id] = ViewNode(
                    n.id, "? $task", ANSWER_KINDS[feedback] ?: "ANSWER",
                    detail = listOf(
                        "Question: $task",
                        "Answer: " + n.properties["outcome"]?.toString().orEmpty().take(240),
                        when (feedback) { "up" -> "👍 you marked it right: similar questions see it first"
                            "down" -> "👎 you marked it wrong: it is never shown again"
                            else -> "No verdict yet" },
                    ),
                )
            }
        }
    }
    val subjectOf = graph.edges.filter { it.type == "SUBJECT_OF" }.associate { it.to to it.from }
    val objectOf = graph.edges.filter { it.type == "OBJECT" }.associate { it.from to it.to }
    val edges = mutableListOf<ViewEdge>()
    for (fact in graph.nodes.filter { "Fact" in it.labels }) {
        val s = subjectOf[fact.id] ?: continue
        val o = objectOf[fact.id]
        if (o != null && s in nodes && o in nodes) {
            edges += ViewEdge(s, o, fact.caption, fact.ended)
        } else if (o == null && s in nodes) { // a value fact: its value as its own small node
            val valueId = fact.id + ":value"
            nodes[valueId] = ViewNode(valueId, fact.properties["value_text"]?.toString() ?: "?", "VALUE", fact.ended)
            edges += ViewEdge(s, valueId, fact.caption, fact.ended)
        }
    }
    // An answer's tool rounds: drawn as one line from the answer to each entity they looked up.
    val traceOfStep = graph.edges.filter { it.type == "HAS_STEP" }.associate { it.to to it.from }
    graph.edges.filter { it.type == "TOUCHED" }
        .mapNotNull { e -> traceOfStep[e.from]?.let { it to e.to } }.distinct()
        .forEach { (trace, entity) -> if (trace in nodes && entity in nodes) edges += ViewEdge(trace, entity, "looked up") }
    for (e in graph.edges) {
        val from = resolve(e.from)
        if (e.type == "HAS_PREFERENCE" && from in nodes && e.to in nodes) edges += ViewEdge(from, e.to, "prefers", nodes.getValue(e.to).ended)
        if (e.type == "SUPERSEDED_BY" && e.from in nodes && e.to in nodes) edges += ViewEdge(e.from, e.to, "replaced by", true)
    }
    return ViewGraph(nodes.values.toList(), edges)
}

/** Place the nodes with a force-directed layout (Fruchterman-Reingold): linked nodes pull, all nodes push. */
fun layout(graph: ViewGraph, iterations: Int = 400): Map<String, Offset> {
    val n = graph.nodes.size
    if (n == 0) return emptyMap()
    val random = Random(7) // the same picture every time for the same graph
    val size = 300f * sqrt(n.toFloat())
    val pos = graph.nodes.associate { it.id to Offset(random.nextFloat() * size, random.nextFloat() * size) }.toMutableMap()
    val k = size / sqrt(n.toFloat()) * 0.9f
    var temperature = size / 8
    val ids = graph.nodes.map { it.id }
    repeat(iterations) {
        val move = ids.associateWith { Offset.Zero }.toMutableMap()
        for (i in ids.indices) for (j in i + 1 until ids.size) {
            val delta = pos.getValue(ids[i]) - pos.getValue(ids[j])
            val d = max(delta.getDistance(), 1f)
            val push = delta / d * (k * k / d)
            move[ids[i]] = move.getValue(ids[i]) + push
            move[ids[j]] = move.getValue(ids[j]) - push
        }
        for (e in graph.edges) {
            val delta = pos.getValue(e.from) - pos.getValue(e.to)
            val d = max(delta.getDistance(), 1f)
            val pull = delta / d * (d * d / k)
            move[e.from] = move.getValue(e.from) - pull
            move[e.to] = move.getValue(e.to) + pull
        }
        val center = Offset(size / 2, size / 2)
        for (id in ids) {
            val gravity = (center - pos.getValue(id)) * 0.01f
            val m = move.getValue(id) + gravity
            val d = max(m.getDistance(), 0.01f)
            pos[id] = pos.getValue(id) + m / d * min(d, temperature)
        }
        temperature *= 0.985f
    }
    return pos
}

private fun kindColor(kind: String): Color = when (kind) {
    "PERSON" -> Color(0xFF4C8BF5)
    "LOCATION" -> Color(0xFF34A853)
    "ORGANIZATION" -> Color(0xFF9C5BD6)
    "EVENT" -> Color(0xFFF29900)
    "PREFERENCE" -> Color(0xFFE5508A)
    "VALUE" -> Color(0xFF8D99A6)
    "ANSWER_UP" -> Color(0xFF2E9E5B)
    "ANSWER_DOWN" -> Color(0xFFD64545)
    "ANSWER" -> Color(0xFF8C8C99)
    else -> Color(0xFF12A4AF)
}

/** An answer's kind, by the user's verdict. */
private val ANSWER_KINDS = mapOf("up" to "ANSWER_UP", "down" to "ANSWER_DOWN")
private val ENDED = Color(0xFFB0B0B0)

@Composable
fun GraphScreen(state: UiState, model: ChatViewModel, modifier: Modifier) {
    var showEnded by remember { mutableStateOf(false) }
    var showPreferences by remember { mutableStateOf(true) }
    var showAnswers by remember { mutableStateOf(false) }
    var view by remember { mutableStateOf<ViewGraph?>(null) }
    var positions by remember { mutableStateOf<Map<String, Offset>>(emptyMap()) }
    var selected by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(state.version, state.ready, showEnded, showPreferences, showAnswers) {
        if (!state.ready) return@LaunchedEffect
        val v = toView(model.graph(showEnded, showPreferences, showAnswers))
        positions = withContext(Dispatchers.Default) { layout(v) }
        view = v
        selected = null
    }

    Column(modifier.fillMaxSize()) {
        WhoseMemory(state, model, Modifier.padding(horizontal = 8.dp))
        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(selected = showEnded, onClick = { showEnded = !showEnded }, label = { Text("No longer true") })
            FilterChip(selected = showPreferences, onClick = { showPreferences = !showPreferences }, label = { Text("Preferences") })
            FilterChip(selected = showAnswers, onClick = { showAnswers = !showAnswers }, label = { Text("Answers") })
        }
        val v = view
        when {
            v == null -> Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) { Text("Loading…") }
            v.nodes.isEmpty() -> Box(Modifier.weight(1f).fillMaxWidth().padding(24.dp), contentAlignment = Alignment.Center) {
                Text(
                    if (scenarioOf(state.userId) != null) "This scenario has stored nothing yet: run it in the Eval tab."
                    else "Nothing in memory yet. Tell the chat something about yourself.",
                )
            }
            else -> GraphCanvas(v, positions, selected, { selected = it }, Modifier.weight(1f).fillMaxWidth())
        }
        selected?.let { id -> v?.let { NodeCard(it, id) } }
        Legend(showAnswers)
    }
}

@Composable
private fun GraphCanvas(
    view: ViewGraph,
    positions: Map<String, Offset>,
    selected: String?,
    onSelect: (String?) -> Unit,
    modifier: Modifier,
) {
    val measurer = rememberTextMeasurer()
    val labelColor = MaterialTheme.colorScheme.onSurface
    val edgeColor = MaterialTheme.colorScheme.outline
    var scale by remember(view) { mutableFloatStateOf(0f) } // 0 = fit to the screen first
    var pan by remember(view) { mutableStateOf(Offset.Zero) }
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }
    val radius = 22f

    fun fit(size: IntSize) {
        val xs = positions.values.map { it.x }
        val ys = positions.values.map { it.y }
        val w = (xs.max() - xs.min()).coerceAtLeast(1f) + 200f
        val h = (ys.max() - ys.min()).coerceAtLeast(1f) + 200f
        scale = min(size.width / w, size.height / h).coerceIn(0.2f, 2.5f)
        val mid = Offset((xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2)
        pan = Offset(size.width / 2f, size.height / 2f) - mid * scale
    }

    Canvas(
        modifier
            .pointerInput(view) {
                detectTransformGestures { centroid, move, zoom, _ ->
                    val newScale = (scale * zoom).coerceIn(0.1f, 6f)
                    pan = centroid - (centroid - pan) * (newScale / scale) + move
                    scale = newScale
                }
            }
            .pointerInput(view, positions) {
                detectTapGestures { tap ->
                    val world = (tap - pan) / scale
                    val hit = positions.entries.minByOrNull { (it.value - world).getDistance() }
                    onSelect(hit?.takeIf { (it.value - world).getDistance() * scale < 48f }?.key)
                }
            },
    ) {
        if (canvasSize != IntSize(size.width.toInt(), size.height.toInt())) {
            canvasSize = IntSize(size.width.toInt(), size.height.toInt())
        }
        if (scale == 0f) fit(canvasSize)
        fun at(id: String) = positions.getValue(id) * scale + pan
        val dashed = PathEffect.dashPathEffect(floatArrayOf(10f, 8f))
        val near = selected?.let { s -> view.edges.filter { it.from == s || it.to == s }.flatMap { listOf(it.from, it.to) }.toSet() }

        for (e in view.edges) {
            val faded = near != null && (e.from != selected && e.to != selected)
            val color = (if (e.ended) ENDED else edgeColor).copy(alpha = if (faded) 0.2f else 1f)
            val a = at(e.from)
            val b = at(e.to)
            drawLine(color, a, b, strokeWidth = 3f, pathEffect = if (e.ended) dashed else null)
            arrowHead(a, b, radius * scale.coerceAtMost(1.2f), color)
            if (!faded && scale > 0.35f) label(measurer, e.label, (a + b) / 2f, 10, color)
        }
        for (n in view.nodes) {
            val faded = near != null && n.id !in near && n.id != selected
            val c = at(n.id)
            val color = (if (n.ended) ENDED else kindColor(n.kind)).copy(alpha = if (faded) 0.25f else 1f)
            val r = radius * scale.coerceIn(0.6f, 1.4f)
            drawCircle(color, r, c)
            if (n.id == selected) drawCircle(labelColor, r + 5f, c, style = androidx.compose.ui.graphics.drawscope.Stroke(3f))
            label(measurer, n.caption + if (n.ended) " (ended)" else "", c + Offset(0f, r + 16f), 12, labelColor.copy(alpha = if (faded) 0.3f else 1f))
        }
    }
}

private fun DrawScope.arrowHead(from: Offset, to: Offset, back: Float, color: Color) {
    val d = to - from
    val length = d.getDistance()
    if (length < 1f) return
    val unit = d / length
    val tip = to - unit * back
    val side = Offset(-unit.y, unit.x)
    drawLine(color, tip, tip - unit * 14f + side * 7f, strokeWidth = 3f)
    drawLine(color, tip, tip - unit * 14f - side * 7f, strokeWidth = 3f)
}

private fun DrawScope.label(measurer: TextMeasurer, text: String, center: Offset, sizeSp: Int, color: Color) {
    val shown = if (text.length > 28) text.take(27) + "…" else text
    val layout = measurer.measure(shown, TextStyle(fontSize = sizeSp.sp, color = color))
    drawText(layout, topLeft = center - Offset(layout.size.width / 2f, layout.size.height / 2f))
}

/** The facts around the tapped node, as sentences. */
@Composable
private fun NodeCard(view: ViewGraph, id: String) {
    val names = view.nodes.associate { it.id to it.caption }
    val node = view.nodes.firstOrNull { it.id == id } ?: return
    val lines = view.edges.filter { it.from == id || it.to == id }
        .map { "${names[it.from]} ${it.label} ${names[it.to]}" + if (it.ended) "  (no longer true)" else "" }
    Card(Modifier.fillMaxWidth().padding(12.dp).heightIn(max = 180.dp)) {
        Column(Modifier.padding(12.dp).verticalScroll(rememberScrollState())) {
            if (node.detail.isNotEmpty()) {
                Text("Answer (decision trace)", style = MaterialTheme.typography.titleSmall)
                node.detail.forEach { Text(it, style = MaterialTheme.typography.bodySmall) }
                Text("Looked up: " + lines.map { it.substringAfter(" looked up ") }.joinToString(", ").ifEmpty { "nothing" },
                    style = MaterialTheme.typography.bodySmall)
                return@Column
            }
            Text("${node.caption} · ${node.kind.lowercase()}", style = MaterialTheme.typography.titleSmall)
            if (lines.isEmpty()) Text("No facts drawn.", style = MaterialTheme.typography.bodySmall)
            lines.forEach { Text(it, style = MaterialTheme.typography.bodySmall) }
        }
    }
}

@Composable
private fun Legend(answers: Boolean) {
    val kinds = listOf("PERSON", "LOCATION", "ORGANIZATION", "EVENT", "OBJECT", "PREFERENCE")
    val answerKinds = listOf("ANSWER_UP" to "answer 👍", "ANSWER_DOWN" to "answer 👎", "ANSWER" to "answer")
    FlowRow(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        kinds.forEach { Text("● ${it.lowercase()}", color = kindColor(it), style = MaterialTheme.typography.labelSmall, softWrap = false) }
        if (answers) answerKinds.forEach { (kind, label) -> Text("● $label", color = kindColor(kind), style = MaterialTheme.typography.labelSmall, softWrap = false) }
    }
}
