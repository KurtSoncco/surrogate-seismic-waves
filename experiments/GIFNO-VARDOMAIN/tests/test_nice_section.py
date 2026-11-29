"""The Nice grid is a flat 2000 m section inside the frozen envelope. No solve."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external.decision import paper_decision  # noqa: E402
from external.eligibility import classify_section  # noqa: E402
from external.nice_section import (  # noqa: E402
    DEPTH_M,
    GRID_PATH,
    META_PATH,
    VS_ROCK_MPS,
    VS_SOIL_MPS,
    WIDTH_M,
    file_sha256,
    load_envelope,
    section_meta,
    vs_grid,
)
from external.sites import SITES  # noqa: E402


def test_nice_grid_matches_the_hashed_file_and_is_in_domain():
    grid = vs_grid()
    stored = np.load(GRID_PATH)
    np.testing.assert_array_equal(stored["vs"], grid["vs"])
    np.testing.assert_allclose(stored["thickness_m"], grid["thickness_m"])
    assert grid["vs"].shape == (int(DEPTH_M), int(WIDTH_M))
    assert set(np.unique(grid["vs"])) == {VS_SOIL_MPS, VS_ROCK_MPS}
    assert np.all(grid["vs"][0] == VS_SOIL_MPS)
    assert np.all(grid["vs"][-1] == VS_ROCK_MPS)
    thickness = grid["thickness_m"]
    peaks = np.flatnonzero((thickness[1:-1] > thickness[:-2]) & (thickness[1:-1] >= thickness[2:])) + 1
    assert peaks.size == 2
    np.testing.assert_allclose(thickness[peaks], [65.0, 34.0], atol=0.01)

    record = json.loads(META_PATH.read_text())
    assert record["grid_sha256"] == file_sha256(GRID_PATH)
    assert record["solve"] == "not run"
    meta = section_meta(grid)
    decision = classify_section(meta, load_envelope())
    assert decision == record["eligibility"]
    assert decision["tier"] == "in_domain"
    assert decision["reasons"] == []

    nice = next(row for row in SITES if row["geology_id"] == "nice")
    assert nice["geometry_committed"] is True
    study = paper_decision(timing_measured=False, custodian="", cuda=False, sites=SITES)
    assert study["paper"] == "paper_3_descriptive"
    assert study["committed_geologies"] == ["nice"]
