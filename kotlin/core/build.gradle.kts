plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
    `java-library`
}

group = "io.github.pramodthe"
version = "0.1.0"

kotlin {
    jvmToolchain(21)
}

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
sourceSets.main {
    resources.srcDir(copyOntology.map { layout.buildDirectory.dir("generated/ontology").get() })
}

tasks.test {
    useJUnitPlatform()
    // JNA loads Relate's native library; this silences the Java 22+ warning.
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    testLogging { events("failed"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}
