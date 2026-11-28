package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.graph.Database

/** Run by [StorageTest.exitWithoutCloseIsClean] in its own JVM: write, then exit without close(). */
fun main(args: Array<String>) {
    val db = Database(args[0])
    db.run("CREATE (:X)")
}
