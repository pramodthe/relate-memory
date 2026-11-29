pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
    plugins {
        id("com.android.library") version "9.5.2"
        id("com.android.application") version "9.5.2"
    }
}

rootProject.name = "relate-memory-kotlin"

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

include(":core")
include(":adk") // Google ADK integration (relate-memory as an ADK memory service)

// The Android library and the phone demo need the Android SDK (local.properties
// or ANDROID_HOME) and Relate built for Android (scripts/build-relate-android.sh).
// Without them, or with RELATE_MEMORY_JVM_ONLY=1 (as the CI does), the JVM
// library still builds and tests on its own.
val androidSdk = file("local.properties").exists() || System.getenv("ANDROID_HOME") != null
if (androidSdk && System.getenv("RELATE_MEMORY_JVM_ONLY") != "1") {
    include(":android")
    // The phone chat demo lives next to the Streamlit one, in demo/android_chat.
    include(":demo")
    project(":demo").projectDir = file("../demo/android_chat")
}
