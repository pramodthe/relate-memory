"""Graph database plumbing (Relate). Knows nothing about conversations or entities.

    database.py   Database: the connection; run(query, **params) -> list of dicts
    schema.py     the constraints and indexes the memory graph needs
"""

from .database import Database
from .schema import (
    CHUNK_VECTOR_INDEX, ENTITY_FULLTEXT_INDEX, MESSAGE_VECTOR_INDEX, TRACE_VECTOR_INDEX, check_embedder, setup_schema,
)

__all__ = [
    "Database", "setup_schema", "check_embedder", "MESSAGE_VECTOR_INDEX", "CHUNK_VECTOR_INDEX", "TRACE_VECTOR_INDEX", "ENTITY_FULLTEXT_INDEX",
]
