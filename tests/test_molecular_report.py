"""Reports display recorded chemical evidence without changing it."""

import csv
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem

from molactagent._molecular_depiction import _layout_quality, prepared_depiction
from molactagent._molecular_report import render_molecular_report
from molactagent.molecular import MolecularResult


@pytest.mark.parametrize("reference", [2, 3, 4, 5, 6])
def test_complex_report_depiction_preserves_graph_and_stereochemistry(reference):
    csv_path = (Path(__file__).resolve().parents[1] /
                "examples/bioactivity-tutorial/reproduction/data/BSLT16.csv")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        smiles = list(csv.DictReader(handle))[reference - 1]["canonical_smiles"]
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)
    original = Chem.MolFromSmiles(canonical)
    drawing, crossings = prepared_depiction(original)
    assert crossings == 0
    assert _layout_quality(drawing)[1] < 2.5
    restored = Chem.MolFromMolBlock(Chem.MolToMolBlock(drawing, forceV3000=True))
    assert Chem.MolToSmiles(restored, isomericSmiles=True) == canonical
    assert original.GetNumConformers() == 0


def test_report_shows_cited_later_reference_and_recorded_class_update():
    panel = {"position": 0, "reference": "A1", "smiles": "COc1ccccc1", "similarity": 0.62, "label": "active"}
    cited = {"position": 1, "reference": "A2", "smiles": "Clc1ccccc1", "similarity": 0.81, "label": "active"}
    available = {"position": 2, "reference": "I1", "smiles": "Cc1ccccc1", "similarity": 0.56, "label": "inactive"}
    result = MolecularResult(
        identifier="Query", smiles="c1ccccc1", label="inactive", confidence=0.68,
        selected_view="halogen_deletion",
        references=[panel],
        evidence_references=[panel, cited, available],
        judgments=[
            {"view": "panel", "repeat": 0, "label": "active", "confidence": 0.8, "parsed": True,
             "evidence": {"rationale": "The overall structure resembles ref=0.", "reference_ids": [0]}},
            {"view": "halogen_deletion", "repeat": 0, "label": "inactive", "confidence": 0.68, "parsed": True,
             "evidence": {"rationale": "Consider the chlorine difference from ref=1.", "reference_ids": [1]}},
        ],
        calls=[],
        decision={"initial_label": "active", "planned": 1,
                  "counts": {"active": 1, "inactive": 0, "uncertain": 0, "failed": 0},
                  "focused": [{"view": "halogen_deletion", "applied": True}]},
    )
    original = deepcopy(result)
    report = render_molecular_report(
        [result], endpoint="Activity in the supplied assay", run={"mode": "replay"},
        reference_notes={1: {"measurement": "<5 nM"}},
        held_out_measurements={0: ">25 nM"},
    )
    assert result == original
    assert "Panel active → final inactive" in report
    assert report.index("Evidence for the initial active assignment") < report.index("Evidence for the final inactive assignment")
    assert "A2 · Active" in report and "href=\"#compound-1-ref-1\"" in report
    assert "Other available references (1)" in report
    assert "&lt;5 nM" in report and "&gt;25 nM" in report
    assert "withheld during prediction" in report
    assert "Aryl chlorine atoms" in report
