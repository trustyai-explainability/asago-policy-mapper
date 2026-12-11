"""Catalog equivalence tests for the ai-atlas-nexus PyPI pin and the package's own reader.

The package reads the Nexus catalog with its own reader (asago_policy_mapper.catalog)
instead of the ai-atlas-nexus library, which is a dev-only dependency. The pinned
population, histogram and fingerprint below are asserted on the catalog loaded
through that reader from the pinned Nexus data, so matching them proves the reader
yields the catalog the library produced. test_reader_matches_library compares the
two directly, field by field.

The migration from the git pin (commit c7a53040, declared as @main) to
ai-atlas-nexus==1.2.5 must not change the risk catalog the pipeline
consumes. These tests load the installed package's catalog with the
production EXCLUDED_TAXONOMIES filter and assert the known post-filter
population, its per-taxonomy histogram and a per-risk content fingerprint
(id, taxonomy, name, description), so a future dependency bump that changes
the catalog fails loudly here instead of shifting retrieval results
silently.
"""

import pytest

from asago_policy_mapper.catalog import Risk, load_nexus_risks
from asago_policy_mapper.cli import EXCLUDED_TAXONOMIES

pytest.importorskip("ai_atlas_nexus", reason="pinned Nexus data comes from the dev-only ai-atlas-nexus package")

# Filtered risk population of the pinned-commit catalog, verified identical
# for the 1.2.5 wheel during the pin migration (same 560 IDs, same names and
# descriptions). If a deliberate upgrade changes this number, update it here
# and re-run the battery smoke.
EXPECTED_FILTERED_RISKS = 560

_TAXONOMY_HISTOGRAM = {
    "ibm-risk-atlas": 99,
    "ai-risk-taxonomy": 314,
    "credo-ucf": 49,
    "eticas-ai-risk-taxonomy": 64,
    "mit-ai-risk-repository": 24,
    "owasp-ast10": 10,
}

# sha256 over the sorted "id|taxonomy|name|description" triples of the
# filtered catalog (joined with newlines, UTF-8). This pins the per-risk
# content — IDs, taxonomy assignments, names and descriptions — not just the
# counts: a bump that changes any of them while keeping the population fails
# here instead of shifting retrieval results silently. The value below
# matches both the 1.2.5 wheel and the pre-migration git pin (commit
# c7a53040), each loaded with its own library version.
#
# To update after a deliberate ai-atlas-nexus upgrade:
#   1. Review the catalog diff (the slow test with NEXUS_PIN_EQUIVALENCE_DIR
#      set compares old vs new content).
#   2. Re-measure: uv run python -c "from asago_policy_mapper.cli import \
#      EXCLUDED_TAXONOMIES; from asago_policy_mapper.catalog import load_nexus_risks; \
#      from ai_atlas_nexus.data import get_data_path; \
#      import hashlib; risks=[r for r in load_nexus_risks(get_data_path()) \
#      if getattr(r,'isDefinedByTaxonomy','') not in EXCLUDED_TAXONOMIES]; \
#      print(hashlib.sha256('\n'.join(sorted(f'{r.id}|{r.isDefinedByTaxonomy}|{r.name}|{r.description}' \
#      for r in risks)).encode()).hexdigest())"
#   3. Update EXPECTED_FILTERED_RISKS, _TAXONOMY_HISTOGRAM and this
#      fingerprint together in one reviewed commit.
EXPECTED_CATALOG_FINGERPRINT = "9c091edf84586c36096cb1b1041c40c9ac9401ab2491b729229537d524fc2483"


def _filtered(risks):
    return [r for r in risks if getattr(r, "isDefinedByTaxonomy", "") not in EXCLUDED_TAXONOMIES]


def _pinned_data_dir():
    from ai_atlas_nexus.data import get_data_path

    return get_data_path()


def _reader_risks():
    """The filtered catalog as production loads it: our reader over the pinned Nexus data."""
    return _filtered(load_nexus_risks(_pinned_data_dir()))


def _library_all_risks():
    from ai_atlas_nexus import AIAtlasNexus

    return AIAtlasNexus().get_all_risks()


def _comparable(value):
    if value in (None, "", []):
        return None
    return sorted(map(str, value)) if isinstance(value, list) else str(value)


def test_reader_matches_library():
    """Our reader yields the library's risks: same ids, same values for every model field.

    Order is not compared: the library reads files in filesystem order, while the
    reader sorts them so its output is the same on every machine.
    """
    reader, library = load_nexus_risks(_pinned_data_dir()), _library_all_risks()

    assert len(reader) == len({r.id for r in reader})
    assert sorted(r.id for r in reader) == sorted(r.id for r in library)
    by_id = {r.id: r for r in library}
    mismatches = [
        (ours.id, field)
        for ours in reader
        for field in Risk.model_fields
        if _comparable(getattr(ours, field)) != _comparable(getattr(by_id[ours.id], field, None))
    ]
    assert mismatches == []


def test_installed_package_catalog_matches_pinned_population():
    """The catalog read from the pinned Nexus data yields the pinned 560 filtered risks."""
    risks = _reader_risks()

    assert len(risks) == EXPECTED_FILTERED_RISKS


def test_installed_package_catalog_taxonomy_histogram():
    """The filtered risks keep the pinned per-taxonomy distribution."""
    from collections import Counter

    risks = _reader_risks()

    histogram = Counter(r.isDefinedByTaxonomy for r in risks)
    assert dict(histogram) == _TAXONOMY_HISTOGRAM


def test_installed_package_catalog_content_fingerprint():
    """The filtered catalog's per-risk content matches the pinned fingerprint.

    Counts and the histogram cannot detect changed names, descriptions or
    taxonomy assignments; this fingerprint covers all four per-risk fields
    (id, taxonomy, name, description). It runs in the fast suite, so content
    drift fails CI without needing the old pinned tree (see the slow test
    below for the old-vs-new comparison to run when the pin moves).
    """
    import hashlib

    risks = _reader_risks()

    payload = "\n".join(sorted(f"{r.id}|{r.isDefinedByTaxonomy}|{r.name}|{r.description}" for r in risks))
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    assert fingerprint == EXPECTED_CATALOG_FINGERPRINT


def test_installed_package_catalog_excludes_no_excluded_taxonomy():
    """No excluded taxonomy leaks into the filtered catalog."""
    risks = _reader_risks()

    assert all(r.isDefinedByTaxonomy not in EXCLUDED_TAXONOMIES for r in risks)


def test_installed_package_catalog_risk_ids_unique():
    """Risk IDs are unique after filtering (variant collapsing relies on distinct IDs)."""
    risks = _reader_risks()

    ids = [r.id for r in risks]
    assert len(ids) == len(set(ids))


@pytest.mark.slow
def test_pinned_commit_catalog_matches_installed_package():
    """Full equivalence check against the pinned git commit's catalog.

    Marked slow: it loads a second full catalog in a subprocess. Run it when
    the pin moves. Requires a checkout of the old pinned commit laid out as a
    source tree (``<dir>/src/ai_atlas_nexus/...``) in ``NEXUS_PIN_EQUIVALENCE_DIR``.

    The pinned tree is loaded with its own models in a subprocess, because the
    installed wheel's datamodel cannot validate the old pin's raw YAML (the pin
    sits commits ahead of the released tag and carries slot changes). Each
    catalog is therefore loaded by the library version it shipped with, which
    is also how production consumed the pin.
    """
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    tree = os.environ.get("NEXUS_PIN_EQUIVALENCE_DIR")
    if not tree:
        pytest.skip("no pinned-commit data tree available (set NEXUS_PIN_EQUIVALENCE_DIR to compare)")
    src_dir = Path(tree) / "src"
    assert (src_dir / "ai_atlas_nexus" / "data" / "knowledge_graph").exists(), f"pinned tree missing: {src_dir}"

    # Load the pinned tree with its own code in a subprocess.
    loader = (
        "import sys; sys.path.insert(0, {src!r});\n"
        "from ai_atlas_nexus import AIAtlasNexus;\n"
        "from asago_policy_mapper.cli import EXCLUDED_TAXONOMIES;\n"
        "n = AIAtlasNexus();\n"
        "catalog = {{r.id: [r.name, r.description] for r in n.get_all_risks()\n"
        "           if getattr(r, 'isDefinedByTaxonomy', '') not in EXCLUDED_TAXONOMIES}};\n"
        "print(json.dumps(catalog))"
    ).format(src=str(src_dir))
    proc = subprocess.run(
        [sys.executable, "-c", "import json;\n" + loader],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": ""},
    )
    pinned = {k: tuple(v) for k, v in json.loads(proc.stdout).items()}

    installed = {r.id: (r.name, r.description) for r in _reader_risks()}

    assert pinned == installed
