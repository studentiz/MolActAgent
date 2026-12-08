"""Keep the released default, recorded requests, and evaluation path aligned."""

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("rdkit")

from molactagent import _molecular_cli
from molactagent.cli import main
from molactagent._molecular_profiles import DEFAULT_POLICY, _LEGACY_DEFAULT_NAME
from molactagent._molecular_recording import ReplayClient
from molactagent.molecular import MolecularClassifier


CASE = Path(__file__).resolve().parents[1] / "examples" / "offline-molecular"


class Scripted:
    model_name = "scripted-example"

    def __init__(self, calls):
        self.calls = calls

    def chat(self, *, tag, **kwargs):
        return self.calls[tag]["response"]


def test_default_default_cli_and_python_match_explicit_profile(tmp_path, monkeypatch):
    recording = json.loads((CASE / "responses.json").read_text())
    client = Scripted(recording["calls"])
    monkeypatch.setattr(_molecular_cli, "build_llm_client", lambda _: client)
    cli_args = ["molecular", "--reference", str(CASE / "reference.csv"), "--test", str(CASE / "query.csv"),
                "--id-column", "id", "--endpoint", "@" + str(CASE / "endpoint.txt"),
                "--api-key", "fixture", "--base-url", "https://example.invalid/v1", "--model", client.model_name]
    outputs, hashes = [], []
    for name, opts in (("implicit", []), ("pinned", ["--molecular-profile", DEFAULT_POLICY.name]),
                       ("legacy", ["--molecular-profile", _LEGACY_DEFAULT_NAME])):
        path = tmp_path / name
        assert main([*cli_args, *opts, "-o", str(path), "--record", str(path / "calls.json")]) == 0
        outputs.append(json.loads((path / "predictions.json").read_text()))
        artifact = json.loads((path / "calls.json").read_text())
        assert artifact["settings"] == recording["settings"]
        hashes.append({key: call["request_sha256"] for key, call in artifact["calls"].items()})
    assert all(output == outputs[0] for output in outputs)
    assert all(digest == hashes[0] for digest in hashes)
    assert len(hashes[0]) == 10
    assert outputs[0]["run"]["transport"] == {"timeout_seconds": 180.0, "max_retries": 3}
    replay = ReplayClient(tmp_path / "implicit" / "calls.json")
    model = MolecularClassifier(replay, **replay.settings)
    model.fit(pd.read_csv(CASE / "reference.csv"), id_column="id")
    queries = pd.read_csv(CASE / "query.csv")
    results = model.predict(queries, id_column="id")
    assert [(r.identifier, r.label) for r in results] == [("Q1", "active"), ("Q2", "inactive")]
    assert results[0].decision["counts"] == {"active": 2, "inactive": 3, "uncertain": 0, "failed": 0}
    assert results[0].decision["method"] == "active_vote_threshold"


def test_default_loocv_holds_out_the_candidate_and_replays(tmp_path):
    class Active:
        model_name = "fixture"

        def chat(self, **kwargs):
            return '{"choice":"active", "confidence": 0.8}'

    data = pd.read_csv(CASE / "reference.csv")
    live = MolecularClassifier(Active()).fit(data, id_column="id")
    results = live.predict_loocv(record=True)
    assert all(row.identifier not in {ref["reference"] for ref in row.evidence_references} for row in results)
    assert len(results) == len(data)
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(live.recording))
    replay = ReplayClient(path)
    assert MolecularClassifier(replay, **replay.settings).fit(data, id_column="id").predict_loocv() == results


def test_new_requests_follow_the_configured_assay_cutoff():
    class CapturingClient:
        model_name = "fixture"

        def __init__(self):
            self.messages = []

        def chat(self, **kwargs):
            self.messages.extend(item["content"] for item in kwargs["messages"])
            return '{"choice":"active", "confidence":0.8}'

    reference = pd.read_csv(CASE / "reference.csv")
    reference["potency"] = [6.0 if label == "active" else 5.0 for label in reference["label"]]
    client = CapturingClient()
    classifier = MolecularClassifier(client, pchembl_threshold=5.5, labels_from_pchembl=True)
    classifier.fit(reference, id_column="id", pchembl_column="potency")
    classifier.predict(pd.read_csv(CASE / "query.csv"), id_column="id")
    assert client.messages
    assert any("Active at pChEMBL ≥ 5.5." in message for message in client.messages)
    assert all("7.0 threshold" not in message and "pchembl_estimate" not in message for message in client.messages)
