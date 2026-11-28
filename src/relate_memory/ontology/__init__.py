"""The ontology: the rulebook for what the memory graph may contain.

    models.py       Ontology, load_ontology(): read the YAML file, check facts against it
    personal.yaml   the rules for a personal assistant (edit this to change them)
"""

from .models import (
    BASE_TYPES, DEFAULT_ONTOLOGY_FILE, VALUE_KINDS, EntityTypeDef, Ontology, RelationshipDef, ValueDef, load_ontology,
)

__all__ = [
    "Ontology", "EntityTypeDef", "RelationshipDef", "ValueDef", "load_ontology", "BASE_TYPES", "DEFAULT_ONTOLOGY_FILE",
    "VALUE_KINDS",
]
