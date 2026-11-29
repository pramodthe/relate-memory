// The phone chat demo: the Streamlit demo's features as an Android app.
//
// Build and install from kotlin/:  ./gradlew :demo:installDebug
// The LLM and embedder settings are read from the repo's .env when the app is
// BUILT and end up inside the app, so keep the built app to yourself.
plugins {
    id("com.android.application")
    alias(libs.plugins.kotlin.compose)
}

// The repo's .env: KEY=value lines (comments and blanks skipped).
val dotenv: Map<String, String> = rootProject.file("../.env").takeIf { it.exists() }?.readLines().orEmpty()
    .map { it.trim() }
    .filter { it.isNotEmpty() && !it.startsWith("#") && '=' in it }
    .associate { it.substringBefore('=').trim() to it.substringAfter('=').trim().trim('"', '\'') }

fun setting(name: String, default: String = ""): String = System.getenv(name) ?: dotenv[name] ?: default
fun quoted(value: String) = "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"") + "\""

android {
    namespace = "io.github.pramodthe.relatememory.demo"
    compileSdk {
        version = release(37) { minorApiLevel = 2 } // Compose needs 37.1+
    }

    defaultConfig {
        applicationId = "io.github.pramodthe.relatememory.demo"
        minSdk = 31
        targetSdk = 37
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += listOf("arm64-v8a") }

        buildConfigField("String", "LLM_BASE_URL", quoted(setting("OPENAI_BASE_URL", "https://api.openai.com/v1")))
        buildConfigField("String", "LLM_API_KEY", quoted(setting("OPENAI_API_KEY")))
        buildConfigField("String", "LLM_MODEL", quoted(setting("LLM_MODEL")))
        buildConfigField("String", "EMBEDDING_BASE_URL", quoted(setting("EMBEDDING_BASE_URL", setting("OPENAI_BASE_URL", "https://api.openai.com/v1"))))
        buildConfigField("String", "EMBEDDING_API_KEY", quoted(setting("EMBEDDING_API_KEY", setting("OPENAI_API_KEY"))))
        buildConfigField("String", "EMBEDDING_MODEL", quoted(setting("EMBEDDING_MODEL", "text-embedding-3-small")))
        // The embedder's vector size if known (e.g. 4096 for Qwen3-Embedding-8B); 0 asks the API at start.
        buildConfigField("int", "EMBEDDING_DIMENSIONS", setting("EMBEDDING_DIMENSIONS", "0").toIntOrNull()?.toString() ?: "0")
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
        resources.excludes += listOf("META-INF/AL2.0", "META-INF/LGPL2.1", "META-INF/LICENSE*", "META-INF/NOTICE*",
            "META-INF/INDEX.LIST", "META-INF/DEPENDENCIES") // the last two: twice in Google's libraries (ADK)
    }
}

kotlin {
    jvmToolchain(21)
}

dependencies {
    implementation(project(":android"))
    implementation(project(":adk")) // the Google ADK agent (Eval tab: Agent)
    implementation(libs.adk.openai) // ADK's OpenAI-compatible model
    val composeBom = platform("androidx.compose:compose-bom:2026.11.01")
    implementation(composeBom)
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.19.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.11.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.11.1")
    // On-device embeddings: EmbeddingGemma on the GPU through LiteRT (the model is downloaded in the app).
    implementation("com.google.ai.edge.litert:litert:2.4.1")
    implementation("com.google.ai.edge.litert:litert-gpu:2.4.1")
}

// Optional, not in the repo: local experiments (e.g. on-device extraction tests) can add
// debug-only code in src/debug and their dependencies in local.gradle.kts.
if (file("local.gradle.kts").exists()) apply(from = "local.gradle.kts")
