plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
    `java-library`
    `maven-publish`
}

group = "io.github.pramodthe"
version = "0.3.1"

description = "Long-term memory for AI agents as a graph in one local Relate file (Kotlin, JVM and Android)."

kotlin {
    jvmToolchain(21)
}

java {
    withSourcesJar()
    withJavadocJar()
}

// io.github.pramodthe:relate-memory-core. Relate's client is not a dependency: on a
// desktop JVM add ai.relatedb:relate, on Android use relate-memory-android.
publishing {
    publications.register<MavenPublication>("maven") {
        artifactId = "relate-memory-core"
        from(components["java"])
    }
}
apply(from = rootProject.file("gradle/publish.gradle.kts"))

dependencies {
    api(libs.coroutines.core)
    api(libs.serialization.json) // public: ChatModel takes tool definitions as JsonObject
    implementation(libs.okhttp)
    implementation(libs.snakeyaml.engine)
    // The Relate client is brought by the app: the Maven jar on desktop JVMs,
    // the Android build (step 2) on phones. Tests use the Maven jar (macOS native).
    compileOnly(libs.relate)
    testImplementation(libs.relate)
    testImplementation(kotlin("test"))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.junit.launcher)
}

// One source of truth for the ontology: the Python package's personal.yaml.
val copyOntology = tasks.register<Copy>("copyOntology") {
    from(rootProject.file("../src/relate_memory/ontology/personal.yaml"))
    into(layout.buildDirectory.dir("generated/ontology/io/github/pramodthe/relatememory/ontology"))
}
// And for the memory graph viewer: the Python package's page (relate_memory/viewer).
val copyViewer = tasks.register<Copy>("copyViewer") {
    from(rootProject.file("../src/relate_memory/viewer/memory_graph.html"))
    into(layout.buildDirectory.dir("generated/viewer/io/github/pramodthe/relatememory/viewer"))
}

sourceSets.main {
    resources.srcDir(copyOntology.map { layout.buildDirectory.dir("generated/ontology").get() })
    resources.srcDir(copyViewer.map { layout.buildDirectory.dir("generated/viewer").get() })
}

tasks.test {
    useJUnitPlatform()
    // JNA loads Relate's native library; this silences the Java 22+ warning.
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    testLogging { events("failed"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}
