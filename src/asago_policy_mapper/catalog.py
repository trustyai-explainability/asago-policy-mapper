"""Risk model and reader for AI Atlas Nexus catalog data.

The pipeline only needs a handful of fields from each risk, so this module
defines its own ``Risk`` model and reads the Nexus YAML knowledge graph
directly, without importing the ``ai-atlas-nexus`` package at runtime. The
user points ``--nexus-base-dir`` / ``NEXUS_BASE_DIR`` at a Nexus clone (or at
its ``knowledge_graph`` folder) and the risks are loaded from there.

The reader reproduces how the Nexus library assembles risks: every ``*.yaml``
file under the folder is loaded, entries sharing an id are merged across
files (risk definitions in one file, ``mappings/`` entries in others), and
the entries typed ``Risk`` are returned in first-seen order.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

# Location of the knowledge graph inside an ai-atlas-nexus clone.
_CLONE_KNOWLEDGE_GRAPH = Path("src") / "ai_atlas_nexus" / "data" / "knowledge_graph"

NEXUS_SETUP_HINT = (
    "Clone the AI Atlas Nexus data (https://github.com/IBM/ai-atlas-nexus) and point "
    "NEXUS_BASE_DIR or --nexus-base-dir at the clone or its knowledge_graph folder, "
    "or pass --custom-taxonomy to run on your own risks only."
)


class NexusDataNotFoundError(ValueError):
    """Raised when no usable Nexus risk data is found."""


class Risk(BaseModel):
    """A catalog risk: the subset of the Nexus ``Risk`` fields the pipeline reads.

    Unknown keys are ignored, so full Nexus entries (and newer Nexus releases
    that add fields) load without errors.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str | None = None
    description: str | None = None
    concern: str | None = None
    isDefinedByTaxonomy: str | None = None
    isPartOf: str | None = None
    risk_type: str | None = None
    type: str = "Risk"
    exact_mappings: list[str] = Field(default_factory=list)
    close_mappings: list[str] = Field(default_factory=list)
    broad_mappings: list[str] = Field(default_factory=list)
    narrow_mappings: list[str] = Field(default_factory=list)
    related_mappings: list[str] = Field(default_factory=list)


def knowledge_graph_dir(base_dir: str | Path) -> Path:
    """Return the knowledge graph folder for a Nexus clone root or the folder itself.

    A clone root is recognised by its ``src/ai_atlas_nexus/data/knowledge_graph``
    subfolder; any other path is taken to be the knowledge graph folder. The
    path is not required to exist.
    """
    base = Path(base_dir).expanduser()
    clone_kg = base / _CLONE_KNOWLEDGE_GRAPH
    return clone_kg if clone_kg.is_dir() else base


def _merge_entity(combined: dict[str, Any], entity: dict[str, Any]) -> None:
    """Merge a later occurrence of an entity into the first one (Nexus semantics).

    New keys are added; a non-empty list gains the items it lacks; any other
    value is replaced by the later one.
    """
    for key, value in entity.items():
        if key == "id":
            continue
        current = combined.get(key)
        if key not in combined:
            combined[key] = value
        elif isinstance(current, list) and current:
            for item in value or []:
                if item not in current:
                    current.append(item)
        else:
            combined[key] = value


def _load_entities(kg_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """Load and merge all entities under ``kg_dir`` as (collection, entity) pairs."""
    merged: dict[str, dict[str, Any]] = {}
    first_seen: list[tuple[str, str]] = []
    # Sorted so the merge order, and with it the result, is the same on every
    # filesystem; rglob also treats glob characters in kg_dir as literal text.
    for path in sorted(kg_dir.rglob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            logger.warning("Skipping unreadable Nexus file %s: %s", path, exc)
            continue
        if not isinstance(raw, dict):
            continue
        for collection, items in raw.items():
            if not isinstance(items, list):
                continue
            for entity in items:
                if not isinstance(entity, dict) or "id" not in entity:
                    continue
                eid = entity["id"]
                if eid in merged:
                    _merge_entity(merged[eid], entity)
                else:
                    merged[eid] = dict(entity)
                    first_seen.append((collection, eid))
    return [(collection, merged[eid]) for collection, eid in first_seen]


def load_nexus_risks(base_dir: str | Path | None) -> list[Risk]:
    """Load all risks from a Nexus clone root or knowledge graph folder.

    Raises NexusDataNotFoundError when no folder is given, the folder does not
    exist, or it holds no risk entries.
    """
    if base_dir is None or not str(base_dir).strip():
        raise NexusDataNotFoundError(f"No Nexus data directory set. {NEXUS_SETUP_HINT}")
    kg_dir = knowledge_graph_dir(base_dir)
    if not kg_dir.is_dir():
        raise NexusDataNotFoundError(f"Nexus data directory not found: {kg_dir}. {NEXUS_SETUP_HINT}")

    risks = [
        Risk.model_validate(entity)
        for collection, entity in _load_entities(kg_dir)
        if collection == "entries" and entity.get("type") == "Risk"
    ]
    if not risks:
        raise NexusDataNotFoundError(f"No Nexus risk entries found under {kg_dir}. {NEXUS_SETUP_HINT}")
    logger.info("Loaded %d Nexus risks from %s", len(risks), kg_dir)
    return risks
