plugins {
    kotlin("jvm") version "2.4.21"
    application
}

kotlin {
    jvmToolchain(21)
}

dependencies {
    implementation("io.github.pramodthe:relate-memory-adk:0.3.0")                    // memory for ADK
    implementation("ai.relatedb:relate:1.4.0")                                       // Relate, on a desktop JVM
    implementation("com.google.adk:google-adk-kotlin-integrations-openai:1.6.0")     // an OpenAI-compatible model
}

application {
    mainClass.set("MainKt")
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED") // Relate's native library
}
