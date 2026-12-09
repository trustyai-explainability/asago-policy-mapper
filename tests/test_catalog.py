"""Tests for the Nexus catalog reader and the package's own Risk model."""

import pytest
import yaml

from asago_policy_mapper.catalog import (
    NexusDataNotFoundError,
    Risk,
    knowledge_graph_dir,
    load_nexus_risks,
)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data, sort_keys=False))


def _risk(rid, **fields):
    return {"id": rid, "name": rid, "description": f"{rid} text.", "type": "Risk", **fields}


@pytest.fixture
def kg(tmp_path):
    """A small knowledge_graph folder: risk definitions plus a mappings/ file."""
    kg = tmp_path / "knowledge_graph"
    _write(
        kg / "atlas.yaml",
        {
            "taxonomies": [{"id": "tax-a", "name": "Taxonomy A"}],
            "entries": [
                _risk("a-1", isDefinedByTaxonomy="tax-a", close_mappings=["b-1"]),
                _risk("a-2", isDefinedByTaxonomy="tax-a", isPartOf="a-1"),
            ],
            "actions": [{"id": "act-1", "name": "An action", "type": "Action"}],
        },
    )
    _write(
        kg / "mappings" / "a_to_b.yaml",
        {
            "entries": [
                {"id": "a-1", "close_mappings": ["b-1", "b-2"], "related_mappings": ["b-3"], "type": "Risk"},
            ]
        },
    )
    return kg


def test_merges_mapping_entries_into_risks_by_id(kg):
    risks = {r.id: r for r in load_nexus_risks(kg)}

    assert set(risks) == {"a-1", "a-2"}
    assert risks["a-1"].close_mappings == ["b-1", "b-2"]  # combined, no duplicate
    assert risks["a-1"].related_mappings == ["b-3"]
    assert risks["a-1"].name == "a-1"
    assert risks["a-2"].isPartOf == "a-1"
    assert risks["a-2"].isDefinedByTaxonomy == "tax-a"


def test_excludes_non_risk_entities(kg):
    ids = [r.id for r in load_nexus_risks(kg)]

    assert "act-1" not in ids
    assert "tax-a" not in ids


def test_accepts_clone_root(tmp_path, kg):
    clone = tmp_path / "clone"
    clone_kg = clone / "src" / "ai_atlas_nexus" / "data" / "knowledge_graph"
    clone_kg.parent.mkdir(parents=True)
    kg.rename(clone_kg)

    assert knowledge_graph_dir(clone) == clone_kg
    assert {r.id for r in load_nexus_risks(clone)} == {"a-1", "a-2"}


def test_knowledge_graph_folder_is_used_as_is(kg):
    assert knowledge_graph_dir(kg) == kg


def test_later_scalar_value_replaces_earlier_one(tmp_path):
    kg = tmp_path / "kg"
    _write(kg / "one.yaml", {"entries": [_risk("r", description="first."), {"id": "r", "description": "second."}]})

    assert load_nexus_risks(kg)[0].description == "second."


def test_unknown_fields_are_ignored(tmp_path):
    kg = tmp_path / "kg"
    _write(kg / "one.yaml", {"entries": [_risk("r", tag="r-tag", hasRelatedAction=["act"], someNewField=1)]})

    risk = load_nexus_risks(kg)[0]
    assert risk.id == "r"
    assert not hasattr(risk, "someNewField")


def test_unreadable_file_is_skipped(tmp_path, caplog):
    kg = tmp_path / "kg"
    _write(kg / "good.yaml", {"entries": [_risk("r")]})
    (kg / "bad.yaml").write_text("entries: [unclosed")

    assert [r.id for r in load_nexus_risks(kg)] == ["r"]
    assert "Skipping unreadable Nexus file" in caplog.text


def test_no_directory_set_raises_with_setup_hint():
    with pytest.raises(NexusDataNotFoundError, match="NEXUS_BASE_DIR"):
        load_nexus_risks(None)


def test_missing_directory_raises(tmp_path):
    with pytest.raises(NexusDataNotFoundError, match="not found"):
        load_nexus_risks(tmp_path / "missing")


def test_directory_without_risks_raises(tmp_path):
    _write(tmp_path / "kg" / "other.yaml", {"actions": [{"id": "act", "type": "Action"}]})

    with pytest.raises(NexusDataNotFoundError, match="No Nexus risk entries"):
        load_nexus_risks(tmp_path / "kg")


def test_risk_model_defaults():
    risk = Risk(id="r")

    assert risk.type == "Risk"
    assert risk.isPartOf is None
    assert risk.close_mappings == []
    assert risk.model_copy(update={"description": "d"}).description == "d"
