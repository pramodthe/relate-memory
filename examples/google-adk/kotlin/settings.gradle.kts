// A Google ADK agent with relate-memory, as any app would add it: from the packages only.
pluginManagement {
    repositories {
        gradlePluginPortal()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        mavenLocal() // your own build, if any (./gradlew publishToMavenLocal in the repo's kotlin/)
        mavenCentral()
        maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven") // relate-memory
    }
}

rootProject.name = "relate-memory-adk-example"
