"""Regression tests guarding eval label filters against silent zero-match typos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

from bench_bargein_torture import (
    LEGACY_V1_SCHEMA_VERSION,
    SCHEMA_VERSION,
    build_torture_suites,
    select_vocalsound_rows,
)


def _sample_manifest() -> list[dict[str, str]]:
    return [
        {"path": "c1.wav", "label": "cough"},
        {"path": "t1.wav", "label": "throat_clearing"},
        {"path": "t2.wav", "label": "throatclearing"},
        {"path": "t3.wav", "label": "throat clearing"},
        {"path": "sn1.wav", "label": "sneeze"},
        {"path": "sf1.wav", "label": "sniff"},
        {"path": "sg1.wav", "label": "sigh"},
        {"path": "l1.wav", "label": "laughter"},
    ]


def test_select_vocalsound_rows_canonicalizes_throat_clearing_variants() -> None:
    rows = _sample_manifest()
    matched, counts = select_vocalsound_rows(rows, ("cough", "throat_clearing"))
    assert counts == {"cough": 1, "throat_clearing": 3}
    assert [r["path"] for r in matched] == ["c1.wav", "t1.wav", "t2.wav", "t3.wav"]

    nl_rows, nl_counts = select_vocalsound_rows(
        rows, ("cough", "throat_clearing", "sneeze", "sniff")
    )
    assert nl_counts == {"cough": 1, "throat_clearing": 3, "sneeze": 1, "sniff": 1}
    assert len(nl_rows) == 6


def test_select_vocalsound_rows_raises_on_zero_match_label_typo() -> None:
    rows = [
        {"path": "c1.wav", "label": "cough"},
        {"path": "t1.wav", "label": "throat_clearing"},
        {"path": "sn1.wav", "label": "sneeze"},
        {"path": "sf1.wav", "label": "sniff"},
    ]
    with pytest.raises(ValueError, match="matched 0 rows"):
        select_vocalsound_rows(rows, ("cough", "nonexistent_typo_label"))

    no_tc_rows = [r for r in rows if r["label"] != "throat_clearing"]
    with pytest.raises(ValueError, match="throat_clearing"):
        select_vocalsound_rows(no_tc_rows, ("cough", "throat_clearing"))


def test_legacy_v1_filter_reproduces_historical_throatclearing_omission() -> None:
    rows = [
        {"path": "c1.wav", "label": "cough"},
        {"path": "t1.wav", "label": "throat_clearing"},
        {"path": "sn1.wav", "label": "sneeze"},
        {"path": "sf1.wav", "label": "sniff"},
    ]
    matched, counts = select_vocalsound_rows(
        rows, ("cough", "throat_clearing"), legacy_v1_filter=True
    )
    assert counts == {"cough": 1, "throat_clearing": 0}
    assert [r["path"] for r in matched] == ["c1.wav"]


def test_held_out_manifest_when_cached_includes_throat_clearing_and_preserves_v1_parity() -> (
    None
):
    data_dir = Path.home() / ".cache" / "vocal-cues-v02-data"
    vs_path = data_dir / "vocalsound" / "manifest_test.json"
    if not vs_path.is_file():
        pytest.skip("Local held-out VocalSound cache not present")

    vs_rows = json.loads(vs_path.read_text())
    cough_rows, cough_counts = select_vocalsound_rows(
        vs_rows, ("cough", "throat_clearing")
    )
    nl_rows, nl_counts = select_vocalsound_rows(
        vs_rows, ("cough", "throat_clearing", "sneeze", "sniff")
    )
    assert cough_counts["cough"] == 598
    assert cough_counts["throat_clearing"] == 599
    assert nl_counts["throat_clearing"] == 599
    assert any(r["label"] == "throat_clearing" for r in cough_rows[:40])
    assert any(r["label"] == "throat_clearing" for r in nl_rows[:20])

    _, legacy_fp, legacy_diag = build_torture_suites(
        data_dir, 20261231, legacy_v1_filter=True, return_diagnostics=True
    )
    assert legacy_diag["schema_version"] == LEGACY_V1_SCHEMA_VERSION
    assert legacy_fp == "43cc32387e288889"
    assert legacy_diag["vs_cough_pool_counts"]["throat_clearing"] == 0

    _, fixed_fp, fixed_diag = build_torture_suites(
        data_dir, 20261231, legacy_v1_filter=False, return_diagnostics=True
    )
    assert fixed_diag["schema_version"] == SCHEMA_VERSION
    assert fixed_fp != legacy_fp
    assert fixed_diag["vs_cough_pool_counts"]["throat_clearing"] == 599
    assert fixed_diag["s3a_prespeech_40_counts"]["throat_clearing"] > 0
    assert fixed_diag["s3b_midsentence_40_counts"]["throat_clearing"] > 0
    assert fixed_diag["s3c_nonlaugh_20_counts"]["throat_clearing"] > 0
