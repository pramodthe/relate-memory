# relate-memory packages for Kotlin (a Maven folder)

This branch holds only built packages, no source: it is a Maven repository
that Gradle reads straight from GitHub. The source is on
[main](https://github.com/pramodthe/relate-memory/tree/main/kotlin).

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven")
    }
}

// build.gradle.kts
dependencies {
    implementation("io.github.pramodthe:relate-memory-core:0.2.1")     // desktop JVM, with ai.relatedb:relate:1.4.0
    implementation("io.github.pramodthe:relate-memory-android:0.2.1")  // or Android (Relate included)
    implementation("io.github.pramodthe:relate-memory-adk:0.2.1")      // Google ADK for Kotlin
}
```

Made with `./gradlew publishAllPublicationsToGitHubRepository` in `kotlin/` on main
(the folder `kotlin/build/maven-repo`). relate-memory-android includes Relate
(Apache-2.0); its license is inside the package, under META-INF/relate-memory-android/.
