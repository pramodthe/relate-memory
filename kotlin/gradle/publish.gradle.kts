// Maven publishing, shared by the library modules (:core, :adk, :android): the
// coordinates and the POM every package has. Each module registers its own
// publication (its artifactId and what it contains) and applies this file.
//
//     ./gradlew publishToMavenLocal                         # into ~/.m2, to try them in another app
//     ./gradlew publishAllPublicationsToGitHubRepository   # into build/maven-repo, for the `maven` branch
//
// Apps get the packages from the repo's `maven` branch (a Maven folder on GitHub):
// maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven").
import org.gradle.api.publish.PublishingExtension
import org.gradle.api.publish.maven.MavenPublication

apply(plugin = "maven-publish")

configure<PublishingExtension> {
    repositories {
        // What the `maven` branch holds: copy this folder into it and push.
        maven {
            name = "GitHub"
            url = uri(rootProject.layout.buildDirectory.dir("maven-repo"))
        }
    }
    publications.withType<MavenPublication>().configureEach {
        groupId = "io.github.pramodthe"
        version = project.version.toString()
        pom {
            name.set(artifactId)
            description.set(project.description)
            url.set("https://github.com/pramodthe/relate-memory")
            licenses {
                license {
                    name.set("MIT License")
                    url.set("https://opensource.org/licenses/MIT")
                }
            }
            developers {
                developer {
                    id.set("pramodthe")
                    url.set("https://github.com/pramodthe")
                }
            }
            scm {
                url.set("https://github.com/pramodthe/relate-memory")
                connection.set("scm:git:https://github.com/pramodthe/relate-memory.git")
                developerConnection.set("scm:git:ssh://git@github.com/pramodthe/relate-memory.git")
            }
        }
    }
}
