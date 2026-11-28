package io.github.pramodthe.relatememory

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

/**
 * Write JSON the way Python's `json.dumps` does by default: ", " and ": "
 * between items, non-ASCII characters as \uXXXX escapes.
 *
 * Tool-call arguments are stored as this text, and past tasks show it in the
 * prompt, so a memory file written by the Python package reads the same here.
 */
internal fun pyJsonDumps(element: JsonElement): String = when (element) {
    is JsonNull -> "null"
    is JsonObject -> element.entries.joinToString(", ", "{", "}") { (k, v) -> pyJsonString(k) + ": " + pyJsonDumps(v) }
    is JsonArray -> element.joinToString(", ", "[", "]") { pyJsonDumps(it) }
    is JsonPrimitive -> if (element.isString) pyJsonString(element.content) else element.contentOrNull ?: "null"
}

/** A JSON string literal with Python's default escaping (ensure_ascii=True). */
internal fun pyJsonString(text: String): String {
    val out = StringBuilder("\"")
    for (ch in text) {
        when {
            ch == '"' -> out.append("\\\"")
            ch == '\\' -> out.append("\\\\")
            ch == '\n' -> out.append("\\n")
            ch == '\r' -> out.append("\\r")
            ch == '\t' -> out.append("\\t")
            ch == '\b' -> out.append("\\b")
            ch == '\u000C' -> out.append("\\f")
            ch.code < 0x20 || ch.code > 0x7E -> out.append("\\u%04x".format(ch.code))
            else -> out.append(ch)
        }
    }
    return out.append('"').toString()
}
