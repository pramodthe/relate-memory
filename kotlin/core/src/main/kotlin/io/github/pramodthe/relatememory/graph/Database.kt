package io.github.pramodthe.relatememory.graph

import ai.relatedb.Node
import ai.relatedb.Path
import ai.relatedb.Relationship
import ai.relatedb.VectorValue
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import ai.relatedb.Database as RelateDatabase

/** A query was sent to a database that is already closed. */
class DatabaseClosedException(path: String) : IllegalStateException("the database $path is closed")

/**
 * The one connection to the memory graph file, usable from any thread.
 *
 * Relate runs inside this process (no server, no password); the whole graph
 * lives in one file. Two Relate rules shape this class: only one connection
 * may write to a file at a time, even within one process, and a connection is
 * best used from one thread. So one worker thread owns the only connection,
 * and every query is handed to it and waited for. Queries run one at a time;
 * LLM calls, which take most of the time, still run in parallel.
 *
 * @property path The database file, e.g. "/data/user/0/app/files/memory.rl",
 *     or ":memory:" for a database that only lives until it is closed.
 * @throws ai.relatedb.RelateException If the file is already open for writing
 *     ("storage locked"), by another program or another Database in this process.
 */
class Database(val path: String) : AutoCloseable {
    private val worker: ExecutorService = Executors.newSingleThreadExecutor { task ->
        Thread(task, "relate").apply { isDaemon = true }
    }
    private val closed = AtomicBoolean(false)
    private val db: RelateDatabase
    private val conn: RelateDatabase.Connection
    private val shutdownHook = Thread({ close() }, "relate-close")

    init {
        if (path != ":memory:") File(path).absoluteFile.parentFile?.mkdirs()
        try {
            val opened = onWorker {
                val database = RelateDatabase.open(path)
                try {
                    database to database.connect()
                } catch (error: Throwable) {
                    database.close()
                    throw error
                }
            }
            db = opened.first
            conn = opened.second
        } catch (error: Throwable) {
            worker.shutdown()
            throw error
        }
        // Close at exit even if the program never calls close(), so the file
        // is left clean. (Android may kill the process without running this:
        // apps should close memory in onDestroy or similar.)
        runCatching { Runtime.getRuntime().addShutdownHook(shutdownHook) }
    }

    /**
     * Run one Cypher statement and return its rows.
     *
     * Each statement commits on its own (auto-commit). Values come back as
     * plain Kotlin: String, Long, Double, Boolean, List, Map and java.time
     * values; nodes and relationships become maps of their properties.
     *
     * @param query The Cypher statement, with `$name` placeholders for values.
     * @param params The values for the placeholders, e.g. "user_id" to "alice".
     *     Every placeholder needs one; a missing value fails the query.
     * @return One map per row, keyed by the RETURN names. Empty if the query returns nothing.
     * @throws ai.relatedb.RelateException If the query is invalid or fails.
     * @throws DatabaseClosedException If the database is closed.
     */
    fun run(query: String, params: Map<String, Any?> = emptyMap()): List<Map<String, Any?>> =
        submit(query, params) { value -> plain(value) }

    /** Like [run], with the parameters given as pairs, e.g. `run(q, "user_id" to "alice")`. */
    fun run(query: String, vararg params: Pair<String, Any?>): List<Map<String, Any?>> = run(query, mapOf(*params))

    /**
     * Run one Cypher statement and keep graph objects as they are.
     *
     * Like [run], but nodes, relationships and paths stay [Node],
     * [Relationship] and [Path] (with ids, labels and types). Used to draw the graph.
     */
    fun runRaw(query: String, params: Map<String, Any?> = emptyMap()): List<Map<String, Any?>> =
        submit(query, params) { it }

    /** Close the connection (on its own thread) and stop the worker. Safe to call more than once. */
    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        try {
            onWorker {
                runCatching { conn.close() }
                db.close()
            }
        } finally {
            worker.shutdown()
            runCatching { Runtime.getRuntime().removeShutdownHook(shutdownHook) }
        }
    }

    /** True once [close] was called. */
    val isClosed: Boolean get() = closed.get()

    private fun submit(
        query: String,
        params: Map<String, Any?>,
        convert: (Any?) -> Any?,
    ): List<Map<String, Any?>> {
        if (closed.get()) throw DatabaseClosedException(path)
        val values = params.mapValues { (_, value) -> param(value) }
        return onWorker {
            val result = if (values.isEmpty()) conn.query(query) else conn.query(query, values)
            val columns = result.columns()
            result.rows().map { row ->
                LinkedHashMap<String, Any?>(columns.size).apply {
                    columns.forEachIndexed { index, column -> put(column, convert(row[index])) }
                }
            }
        }
    }

    private fun <T> onWorker(block: () -> T): T = try {
        worker.submit(Callable { block() }).get()
    } catch (error: ExecutionException) {
        throw error.cause ?: error
    }

    private companion object {
        // Kotlin values the Java client doesn't take as they are.
        fun param(value: Any?): Any? = when (value) {
            is FloatArray -> value.map { it.toDouble() }
            is DoubleArray -> value.toList()
            is Set<*> -> value.map(::param)
            is List<*> -> value.map(::param)
            is Map<*, *> -> value.entries.associate { (k, v) -> k.toString() to param(v) }
            is Int -> value.toLong()
            is Float -> value.toDouble()
            else -> value
        }

        fun plain(value: Any?): Any? = when (value) {
            is Node -> value.properties().mapValues { plain(it.value) }
            is Relationship -> value.properties().mapValues { plain(it.value) }
            is Path -> value.elements().map(::plain)
            is VectorValue -> value.toDoubles()
            is List<*> -> value.map(::plain)
            is Map<*, *> -> value.entries.associate { (k, v) -> k.toString() to plain(v) }
            else -> value
        }

        fun VectorValue.toDoubles(): List<Double> = coordinates().map { (it as Number).toDouble() }
    }
}
