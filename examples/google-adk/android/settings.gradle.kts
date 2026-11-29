// A small Android chat app: a Google ADK agent with relate-memory, installed from
// GitHub the way any app would add it.
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        mavenLocal() // your own build, if any (./gradlew publishToMavenLocal in the repo's kotlin/)
        google()
        mavenCentral()
        maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven") // relate-memory
    }
}

rootProject.name = "relate-memory-adk-android"
include(":app")
