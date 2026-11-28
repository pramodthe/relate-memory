plugins {
    alias(libs.plugins.kotlin.jvm) apply false
    alias(libs.plugins.kotlin.serialization) apply false
    // Loaded here with Kotlin's plugin so the two see each other (only :android applies it).
    id("com.android.library") apply false
    id("com.android.application") apply false
    alias(libs.plugins.kotlin.compose) apply false
}
