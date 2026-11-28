package io.github.pramodthe.relatememory.ontology

import org.snakeyaml.engine.v2.api.Load
import org.snakeyaml.engine.v2.api.LoadSettings
import java.io.File

/** The base types every entity type maps to. */
val BASE_TYPES = listOf("PERSON", "ORGANIZATION", "LOCATION", "EVENT", "OBJECT")

/** The kinds of value a value fact can hold. */
val VALUE_KINDS = listOf("datetime", "date", "amount", "number")

/** One kind of thing, e.g. label "Person" with base type "PERSON". */
data class EntityTypeDef(val label: String, val baseType: String, val description: String = "")

/** One allowed fact shape: (source) -[type]-> (target), e.g. Person -[ALLERGIC_TO]-> Object. */
data class RelationshipDef(
    val type: String,
    val source: String,
    val target: String,
    val description: String = "",
    val singleValued: Boolean = false,
    val symmetric: Boolean = false,
)

/** One allowed value fact: (subject) -[type]-> a value, e.g. Event -[SCHEDULED_AT]-> a datetime. */
data class ValueDef(
    val type: String,
    val subjects: List<String>,
    val kind: String,
    val description: String = "",
    val singleValued: Boolean = true,
)

/**
 * The ontology: which kinds of things and facts the memory may contain.
 *
 * Without one, the LLM invents relation names, so the same idea is stored as
 * NEAR in one place and ATTACHED_TO in another, and queries miss half the
 * facts. With one, every fact uses an agreed name, and facts that fit no rule
 * are dropped.
 *
 * @property name The domain name, e.g. "personal".
 * @property entityTypes The kinds of things.
 * @property relationships The allowed facts between things, one rule per (source, target) pair.
 * @property values The allowed value facts.
 */
data class Ontology(
    val name: String,
    val description: String,
    val entityTypes: List<EntityTypeDef> = emptyList(),
    val relationships: List<RelationshipDef> = emptyList(),
    val values: List<ValueDef> = emptyList(),
) {
    /** Return the value types with one current value at a time, e.g. {"SCHEDULED_AT"}. */
    fun singleValuedValueTypes(): Set<String> = values.filter { it.singleValued }.map { it.type }.toSet()

    /** Return the value type's definition, e.g. for "SCHEDULED_AT", or null if it isn't one. */
    fun valueDef(type: String): ValueDef? = values.firstOrNull { it.type == type.uppercase() }

    /** Check that a value fact fits: a known value type, for this kind of subject (e.g. "EVENT"). */
    fun permitsValue(subjectType: String, type: String): Boolean {
        val definition = valueDef(type) ?: return false
        return definition.subjects.any { (baseTypeOf(it) ?: "") == subjectType.uppercase() }
    }

    /** Return the base type for an entity type label ("Person" -> "PERSON"), or null if unknown. */
    fun baseTypeOf(label: String): String? =
        entityTypes.firstOrNull { it.label.lowercase() == label.lowercase() }?.baseType

    /**
     * Check whether a fact fits the ontology; comparison ignores case.
     *
     * @param sourceType The source entity's base type, e.g. "PERSON".
     * @param relType The relation, e.g. "ALLERGIC_TO".
     * @param targetType The target entity's base type, e.g. "OBJECT".
     * @return True if some relationship rule allows exactly this triple.
     */
    fun permits(sourceType: String, relType: String, targetType: String): Boolean {
        val wanted = Triple(sourceType.uppercase(), relType.uppercase(), targetType.uppercase())
        return relationships.any {
            Triple(baseTypeOf(it.source) ?: "", it.type.uppercase(), baseTypeOf(it.target) ?: "") == wanted
        }
    }

    /** Return the relation types with one current target at a time, e.g. {"PARTNER_OF"}. */
    fun singleValuedTypes(): Set<String> = relationships.filter { it.singleValued }.map { it.type }.toSet()

    /** Return the relation types whose direction doesn't matter, e.g. {"SIBLING_OF"}. */
    fun symmetricTypes(): Set<String> = relationships.filter { it.symmetric }.map { it.type }.toSet()

    /** Return each relation name once, in the order the file defines them. */
    fun relationshipTypes(): List<String> = relationships.map { it.type }.distinct()

    /** Return problems with the ontology itself (empty if it is sound). */
    fun validate(): List<String> {
        val problems = mutableListOf<String>()
        val labels = entityTypes.map { it.label.lowercase() }.toSet()
        for (et in entityTypes) {
            if (et.baseType !in BASE_TYPES) problems += "entity type '${et.label}': base_type '${et.baseType}' is not one of $BASE_TYPES"
        }
        for (rel in relationships) {
            for (end in listOf(rel.source, rel.target)) {
                if (end.lowercase() !in labels) problems += "relationship ${rel.type}: '$end' is not a declared entity type"
            }
        }
        for (value in values) {
            if (value.kind !in VALUE_KINDS) problems += "value ${value.type}: kind '${value.kind}' is not one of $VALUE_KINDS"
            for (label in value.subjects) {
                if (label.lowercase() !in labels) problems += "value ${value.type}: '$label' is not a declared entity type"
            }
        }
        return problems
    }
}

/**
 * Load the ontology that ships with this library (the same personal.yaml as the Python package).
 *
 * @throws IllegalArgumentException If the bundled file is unsound (a packaging bug).
 */
fun loadDefaultOntology(): Ontology {
    val stream = Ontology::class.java.getResourceAsStream("personal.yaml")
        ?: error("personal.yaml is missing from the library's resources")
    return parseOntology(stream.bufferedReader().use { it.readText() }, "personal")
}

/** Load an ontology from a YAML file, e.g. File("my_ontology.yaml"). */
fun loadOntology(file: File): Ontology = parseOntology(file.readText(), file.nameWithoutExtension)

/**
 * Parse an ontology from YAML text.
 *
 * A relationship's source and target may each be one label or a list of
 * labels; a list is expanded into one rule per (source, target) pair.
 *
 * @param yaml The YAML text.
 * @param fallbackName The name to use if the file has no `domain.name`.
 * @throws IllegalArgumentException If the ontology is unsound (unknown base
 *     types, or relationships between undeclared entity types).
 */
fun parseOntology(yaml: String, fallbackName: String = "ontology"): Ontology {
    @Suppress("UNCHECKED_CAST")
    val data = Load(LoadSettings.builder().build()).loadFromString(yaml) as Map<String, Any?>
    val domain = data["domain"] as? Map<*, *> ?: emptyMap<String, Any?>()
    fun str(map: Map<*, *>, key: String) = (map[key] as? String).orEmpty().trim()
    fun labels(value: Any?): List<String> = if (value is List<*>) value.map { it.toString() } else listOf(value.toString())
    fun flag(map: Map<*, *>, key: String, default: Boolean) = (map[key] as? Boolean) ?: default
    fun maps(key: String) = (data[key] as? List<*>).orEmpty().filterIsInstance<Map<*, *>>()

    val entityTypes = maps("entity_types").map {
        EntityTypeDef(it["label"].toString(), it["base_type"].toString().uppercase(), str(it, "description"))
    }
    val relationships = maps("relationships").flatMap { r ->
        labels(r["source"]).flatMap { source ->
            labels(r["target"]).map { target ->
                RelationshipDef(
                    type = r["type"].toString().uppercase(), source = source, target = target,
                    description = str(r, "description"),
                    singleValued = flag(r, "single_valued", false), symmetric = flag(r, "symmetric", false),
                )
            }
        }
    }
    val values = maps("values").map {
        ValueDef(
            type = it["type"].toString().uppercase(), subjects = labels(it["subject"]),
            kind = it["kind"].toString(), description = str(it, "description"),
            singleValued = flag(it, "single_valued", true),
        )
    }
    val ontology = Ontology(
        name = (domain["name"] as? String) ?: fallbackName,
        description = (domain["description"] as? String).orEmpty(),
        entityTypes = entityTypes, relationships = relationships, values = values,
    )
    val problems = ontology.validate()
    require(problems.isEmpty()) { "Ontology $fallbackName has problems: " + problems.joinToString("; ") }
    return ontology
}
