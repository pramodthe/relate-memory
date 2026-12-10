// relate-memory for Android: the :core library plus Relate built for Android.
//
// Run scripts/build-relate-android.sh first: it puts librelate_ffi.so and the
// patched Java client in build/relate/. The tests are the :core tests, run on
// a phone: ./gradlew :android:connectedAndroidTest
plugins {
    id("com.android.library")
    `maven-publish`
}

group = "io.github.pramodthe"
version = "0.2.1"

description = "relate-memory for Android: relate-memory-core with Relate built for Android (arm64, Android 12+)."

val relate = rootProject.layout.buildDirectory.dir("relate").get().asFile
val coreTests = layout.buildDirectory.dir("coreTests").get().asFile

android {
    namespace = "io.github.pramodthe.relatememory.android"
    compileSdk = 37

    defaultConfig {
        minSdk = 31 // Relate is built for API 31 (Android 12) and newer
        ndk { abiFilters += listOf("arm64-v8a") } // the only ABI Relate is built for
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    sourceSets {
        getByName("main") {
            java.directories += relate.resolve("client/java").path
            resources.directories += relate.resolve("client/resources").path
            jniLibs.directories += relate.resolve("jniLibs").path
        }
        getByName("androidTest") {
            kotlin.directories += coreTests.path
            resources.directories += rootProject.file("core/src/test/resources").path
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    packaging {
        resources.excludes += listOf("META-INF/AL2.0", "META-INF/LGPL2.1", "META-INF/LICENSE*", "META-INF/NOTICE*")
    }
    publishing {
        singleVariant("release") { withSourcesJar() }
    }
}

// Relate (Apache-2.0) ships inside this package: its license, and what was changed.
val relateNotice = tasks.register<Sync>("relateNotice") {
    from(relate.resolve("src/LICENSE")) { rename { "LICENSE-relate.txt" } }
    from(rootProject.file("android/RELATE-NOTICE.txt"))
    into(layout.buildDirectory.dir("relateNotice/META-INF/relate-memory-android"))
}
android.sourceSets.getByName("main").resources.directories += layout.buildDirectory.dir("relateNotice").get().asFile.path
tasks.named("preBuild") { dependsOn(relateNotice) }

// io.github.pramodthe:relate-memory-android (brings relate-memory-core).
publishing {
    publications.register<MavenPublication>("release") {
        artifactId = "relate-memory-android"
        afterEvaluate { from(components["release"]) }
    }
}
apply(from = rootProject.file("gradle/publish.gradle.kts"))

kotlin {
    jvmToolchain(21)
}

// The :core tests use some of :core's internal functions; let the test code see them.
val coreBuild = rootProject.file("core/build")
tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>().configureEach {
    if (name.contains("AndroidTest")) {
        compilerOptions.freeCompilerArgs.add(
            "-Xfriend-paths=${coreBuild.resolve("libs/core-$version.jar")},${coreBuild.resolve("classes/kotlin/main")}",
        )
    }
}

// The :core tests that make sense on a phone. Left out: StorageTest (starts a
// second JVM, checks desktop paths), the desktop exit helper, the live test.
val copyCoreTests = tasks.register<Sync>("copyCoreTests") {
    from(rootProject.file("core/src/test/kotlin")) {
        exclude("**/StorageTest.kt", "**/ExitWithoutClose.kt", "**/LiveQuickstartTest.kt", "**/SentencePieceGemmaTest.kt")
    }
    into(coreTests)
}
tasks.named("preBuild") { dependsOn(copyCoreTests) }

dependencies {
    api(project(":core"))
    // Relate's Java client (built from source above) calls the engine through JNA.
    api("net.java.dev.jna:jna:5.19.1@aar")
    implementation("com.fasterxml.jackson.core:jackson-databind:2.23.0") // the client's JSON (as its pom.xml)

    androidTestImplementation(kotlin("test-junit")) // kotlin.test's @Test as JUnit 4, as instrumentation needs
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation(libs.coroutines.core)
    androidTestImplementation(libs.serialization.json)
}
