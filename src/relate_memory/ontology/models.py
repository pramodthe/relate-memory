"""The ontology: which kinds of things and facts the memory may contain.

An ontology is the rulebook for the graph. It defines:
- entity types: what kinds of things exist (Person, Location...), each with
  a description written like instructions for a human annotator
- relationships: which facts may exist between them, as typed triples
  (source type) -[TYPE]-> (target type), e.g. Person -[ALLERGIC_TO]-> Object

Without one, the LLM invents relation names, so the same idea is stored as
NEAR in one place and ATTACHED_TO in another, and queries miss half the facts.
With one, every fact uses an agreed name, and facts that fit no rule are dropped.

The ontology lives in a YAML file (ontology/personal.yaml), so it can be
changed or extended without touching code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# The five base types every entity type builds on (Person, Organization,
# Location, Event, Object). Stored on each entity as its `type`.
BASE_TYPES = ("PERSON", "ORGANIZATION", "LOCATION", "EVENT", "OBJECT")

DEFAULT_ONTOLOGY_FILE = Path(__file__).parent / "personal.yaml"


@dataclass(frozen=True)
class EntityTypeDef:
    label: str  # e.g. "Person"
    base_type: str  # one of BASE_TYPES, e.g. "PERSON"
    description: str = ""


@dataclass(frozen=True)
class RelationshipDef:
    """One allowed fact shape: (source) -[type]-> (target)."""

    type: str  # UPPER_SNAKE, e.g. "ALLERGIC_TO"
    source: str  # an entity type label, e.g. "Person"
    target: str  # an entity type label, e.g. "Object"
    description: str = ""
    # One current target per source at a time (a new one ends the old one).
    single_valued: bool = False
    # The direction doesn't matter: A SIBLING_OF B says the same as B SIBLING_OF A.
    symmetric: bool = False


# How a value is written and compared (see ValueDef).
VALUE_KINDS = ("datetime", "date", "amount", "number")


@dataclass(frozen=True)
class ValueDef:
    """One allowed value fact: (subject) -[type]-> a value, e.g. Event -[SCHEDULED_AT]-> a datetime."""

    type: str  # UPPER_SNAKE, e.g. "SCHEDULED_AT"
    subjects: tuple[str, ...]  # entity type labels, e.g. ("Event",)
    kind: str  # one of VALUE_KINDS
    description: str = ""
    # One current value per subject, type and unit (a new value ends the old one).
    single_valued: bool = True


@dataclass
class Ontology:
    name: str
    description: str
    entity_types: list[EntityTypeDef] = field(default_factory=list)
    relationships: list[RelationshipDef] = field(default_factory=list)
    values: list[ValueDef] = field(default_factory=list)

    def single_valued_value_types(self) -> set[str]:
        """Return the value types with one current value at a time, e.g. {"SCHEDULED_AT"}."""
        return {v.type for v in self.values if v.single_valued}

    def value_def(self, type_: str) -> ValueDef | None:
        """Return the value type's definition, e.g. for "SCHEDULED_AT", or None if it isn't one."""
        return next((v for v in self.values if v.type == type_.upper()), None)

    def permits_value(self, subject_type: str, type_: str) -> bool:
        """Check that a value fact fits the ontology: a known value type, for this kind of subject.

        Args:
            subject_type: The subject's base type, e.g. "EVENT".
            type_: The value type, e.g. "SCHEDULED_AT".

        Returns:
            True if the value type exists and allows subjects of that type.
        """
        definition = self.value_def(type_)
        return definition is not None and any(
            (self.base_type_of(label) or "") == subject_type.upper() for label in definition.subjects
        )

    def base_type_of(self, label: str) -> str | None:
        """Return the base type for an entity type label ("Person" -> "PERSON"), or None if unknown."""
        for entity_type in self.entity_types:
            if entity_type.label.lower() == label.lower():
                return entity_type.base_type
        return None

    def permits(self, source_type: str, rel_type: str, target_type: str) -> bool:
        """Check whether a fact fits the ontology.

        Args:
            source_type: The source entity's base type, e.g. "PERSON".
            rel_type: The relation, e.g. "ALLERGIC_TO".
            target_type: The target entity's base type, e.g. "OBJECT".

        Returns:
            True if some relationship rule allows exactly this
            (source type, relation, target type); comparison ignores case.
        """
        wanted = (source_type.upper(), rel_type.upper(), target_type.upper())
        return any(
            (self.base_type_of(rel.source) or "", rel.type.upper(), self.base_type_of(rel.target) or "") == wanted
            for rel in self.relationships
        )

    def single_valued_types(self) -> set[str]:
        """Return the relation types with one current target at a time, e.g. {"PARTNER_OF"}."""
        return {rel.type for rel in self.relationships if rel.single_valued}

    def symmetric_types(self) -> set[str]:
        """Return the relation types whose direction doesn't matter, e.g. {"SIBLING_OF"}."""
        return {rel.type for rel in self.relationships if rel.symmetric}

    def relationship_types(self) -> list[str]:
        """Return each relation name once, in the order the file defines them."""
        return list(dict.fromkeys(rel.type for rel in self.relationships))

    def validate(self) -> list[str]:
        """Return problems with the ontology itself (empty if it is sound).

        Checks that every entity type has a known base type and every
        relationship connects declared entity types.
        """
        problems = []
        labels = {et.label.lower() for et in self.entity_types}
        for et in self.entity_types:
            if et.base_type not in BASE_TYPES:
                problems.append(f"entity type {et.label!r}: base_type {et.base_type!r} is not one of {BASE_TYPES}")
        for rel in self.relationships:
            for end in (rel.source, rel.target):
                if end.lower() not in labels:
                    problems.append(f"relationship {rel.type}: {end!r} is not a declared entity type")
        for value in self.values:
            if value.kind not in VALUE_KINDS:
                problems.append(f"value {value.type}: kind {value.kind!r} is not one of {VALUE_KINDS}")
            for label in value.subjects:
                if label.lower() not in labels:
                    problems.append(f"value {value.type}: {label!r} is not a declared entity type")
        return problems


def load_ontology(path: str | Path = DEFAULT_ONTOLOGY_FILE) -> Ontology:
    """Load an ontology from a YAML file.

    In the file, a relationship's source and target may each be one label or a
    list of labels; a list is expanded into one rule per (source, target) pair.

    Args:
        path: The YAML file, e.g. "ontology/personal.yaml". Defaults to the
            ontology that ships with this project.

    Returns:
        The loaded Ontology.

    Raises:
        ValueError: If the file describes an unsound ontology (unknown base
            types, or relationships between undeclared entity types).
    """
    data = yaml.safe_load(Path(path).read_text())
    domain = data.get("domain", {})
    entity_types = [
        EntityTypeDef(label=e["label"], base_type=e["base_type"].upper(), description=e.get("description", "").strip())
        for e in data.get("entity_types", [])
    ]
    relationships = []
    for r in data.get("relationships", []):
        sources = r["source"] if isinstance(r["source"], list) else [r["source"]]
        targets = r["target"] if isinstance(r["target"], list) else [r["target"]]
        for source in sources:
            for target in targets:
                relationships.append(RelationshipDef(
                    type=r["type"].upper(), source=source, target=target,
                    description=r.get("description", "").strip(), single_valued=bool(r.get("single_valued", False)),
                    symmetric=bool(r.get("symmetric", False)),
                ))
    values = [
        ValueDef(
            type=v["type"].upper(),
            subjects=tuple(v["subject"] if isinstance(v["subject"], list) else [v["subject"]]),
            kind=v["kind"], description=v.get("description", "").strip(),
            single_valued=bool(v.get("single_valued", True)),
        )
        for v in data.get("values", [])
    ]
    ontology = Ontology(
        domain.get("name", Path(path).stem), domain.get("description", ""), entity_types, relationships, values,
    )
    problems = ontology.validate()
    if problems:
        raise ValueError(f"Ontology {path} has problems: " + "; ".join(problems))
    return ontology
