// The LLM and embedding settings are read when the app is BUILT (from environment
// variables, or the repo's .env when built inside this repo) and end up inside the
// app, so keep the built app to yourself.
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val dotenv: Map<String, String> = rootProject.file("../../../.env").takeIf { it.exists() }?.readLines().orEmpty()
    .map { it.trim() }
    .filter { it.isNotEmpty() && !it.startsWith("#") && '=' in it }
    .associate { it.substringBefore('=').trim() to it.substringAfter('=').trim().trim('"', '\'') }

fun setting(name: String, default: String = ""): String = System.getenv(name) ?: dotenv[name] ?: default
fun quoted(value: String) = "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"") + "\""

android {
    namespace = "io.github.pramodthe.relatememory.adkexample"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }

    defaultConfig {
        applicationId = "io.github.pramodthe.relatememory.adkexample"
        minSdk = 31 // relate-memory-android: Android 12 or newer
        targetSdk = 37
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += listOf("arm64-v8a") } // the only ABI Relate is built for

        buildConfigField("String", "LLM_BASE_URL", quoted(setting("OPENAI_BASE_URL", "https://api.openai.com/v1")))
        buildConfigField("String", "LLM_API_KEY", quoted(setting("OPENAI_API_KEY")))
        buildConfigField("String", "LLM_MODEL", quoted(setting("LLM_MODEL", "gpt-4o-mini")))
        buildConfigField("String", "EMBEDDING_BASE_URL", quoted(setting("EMBEDDING_BASE_URL", setting("OPENAI_BASE_URL", "https://api.openai.com/v1"))))
        buildConfigField("String", "EMBEDDING_API_KEY", quoted(setting("EMBEDDING_API_KEY", setting("OPENAI_API_KEY"))))
        buildConfigField("String", "EMBEDDING_MODEL", quoted(setting("EMBEDDING_MODEL", "text-embedding-3-small")))
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    packaging {
        // Files that several libraries ship (two of them twice in Google's libraries).
        resources.excludes += listOf("META-INF/AL2.0", "META-INF/LGPL2.1", "META-INF/LICENSE*", "META-INF/NOTICE*",
            "META-INF/INDEX.LIST", "META-INF/DEPENDENCIES")
    }
}

kotlin {
    jvmToolchain(21)
}

dependencies {
    implementation("io.github.pramodthe:relate-memory-android:0.2.1")             // memory, with Relate for Android
    implementation("io.github.pramodthe:relate-memory-adk:0.2.1")                 // memory for Google ADK
    implementation("com.google.adk:google-adk-kotlin-integrations-openai:1.6.0")  // an OpenAI-compatible model

    val composeBom = platform("androidx.compose:compose-bom:2026.11.01")
    implementation(composeBom)
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.11.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.11.1")
}
