// relate-memory for Google's Agent Development Kit (ADK) for Kotlin: memory as an
// ADK memory service, memory's tools as ADK tools, and a callback that learns from
// each turn. ADK for Kotlin runs on the JVM and on Android.
plugins {
    alias(libs.plugins.kotlin.jvm)
    `java-library`
    `maven-publish`
}

group = "io.github.pramodthe"
version = "0.3.1"

description = "relate-memory for Google's Agent Development Kit (ADK) for Kotlin: memory as an ADK memory service."

kotlin {
    jvmToolchain(21)
}

java {
    withSourcesJar()
    withJavadocJar()
}

// io.github.pramodthe:relate-memory-adk (brings relate-memory-core and ADK for Kotlin).
publishing {
    publications.register<MavenPublication>("maven") {
        artifactId = "relate-memory-adk"
        from(components["java"])
    }
}
apply(from = rootProject.file("gradle/publish.gradle.kts"))

dependencies {
    api(project(":core"))
    api(libs.adk.core)
    // As in :core, the Relate client is brought by the app; tests use the Maven jar.
    testImplementation(libs.relate)
    testImplementation(libs.adk.openai) // the live evaluation: ADK's OpenAI-compatible model
    testImplementation(kotlin("test"))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.junit.launcher)
}

// The tests use :core's test helpers (scripted LLM, word-hash embedder).
val copyCoreFixtures = tasks.register<Copy>("copyCoreFixtures") {
    from(rootProject.file("core/src/test/kotlin/io/github/pramodthe/relatememory/Fixtures.kt"))
    into(layout.buildDirectory.dir("coreFixtures/io/github/pramodthe/relatememory"))
}
kotlin.sourceSets["test"].kotlin.srcDir(copyCoreFixtures.map { layout.buildDirectory.dir("coreFixtures").get() })

tasks.test {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED") // JNA loads Relate's native library
    testLogging { events("failed"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
    // The live evaluation runs only when asked: RELATE_MEMORY_LIVE=1 ./gradlew :adk:test --tests '*AdkEvaluation*'
    environment("RELATE_MEMORY_REPO", rootProject.file("..").absolutePath)
}
