package io.github.pramodthe.relatememory

import ai.relatedb.Database
import kotlin.test.Test
import kotlin.test.assertEquals

/** Relate's Java client runs on this JVM: the foundation everything else needs. */
class RelateSmokeTest {
    @Test
    fun relateRunsInMemory() {
        Database.open(":memory:").use { db ->
            db.connect().use { conn ->
                conn.query("CREATE (:X {n: \$n})", mapOf("n" to 41L))
                val rows = conn.query("MATCH (x:X) RETURN x.n + 1 AS n").rows()
                assertEquals(listOf(listOf<Any?>(42L)), rows)
            }
        }
    }
}
