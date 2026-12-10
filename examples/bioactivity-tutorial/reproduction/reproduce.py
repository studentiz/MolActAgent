"""Reproduce the MolActAgent compound bioactivity example."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from evaluation import (
    aligned, compare_csv, compare_summary, csv_rows, group_rows, headline, json_data, metrics, write_csv,
)
from panel_stage import BASE_URL, MAX_TOKENS, MODEL, prevent_network
from review_stage import run as review_folds

REFERENCE_RESULTS = ROOT / "results/assay_assessment"
REFERENCE_TABLES = (
    "molecule_predictions.csv", "reference_support_audit.csv", "task_metrics.csv",
)


def verify_inputs(manifest: list[dict]) -> dict[str, list[str]]:
    if len({item["dataset"] for item in manifest}) != 8 or sum(item["n"] for item in manifest) != 154:
        raise ValueError("The bundled measurement manifest is incomplete or inconsistent.")
    truth = {}
    for item in manifest:
        path = (ROOT / item["path"]).resolve()
        if not path.is_relative_to(ROOT / "data"):
            raise ValueError(f"Input leaves the bundled dataset directory: {item['path']}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Frozen input has changed: {path.name}")
        labels = [row["class_label"] for row in csv_rows(path)]
        if Counter(labels) != item["classes"] or len(labels) != item["n"]:
            raise ValueError(f"Class labels or counts differ: {path.name}")
        truth[item["dataset"]] = labels
    return truth


def audit_fresh_prompts(calls: list[dict]) -> dict:
    """Compare fresh request hashes with archived prompts without replaying replies."""
    tasks = sorted({entry["tag"].split(":", 1)[0] for entry in calls})
    archived_by_task = {}
    for dataset in tasks:
        path = ROOT / f"evidence/panel/{dataset}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            archived_by_task[dataset] = {
                entry["tag"]: entry["request_sha256"]
                for entry in (json.loads(line) for line in handle)
            }

    matched, mismatched, new_primary_tags, fresh_repair_tags = [], [], [], []
    for entry in calls:
        tag = entry["tag"]
        dataset = tag.split(":", 1)[0]
        if tag.endswith("_a1"):
            # Follow-up prompts depend on the fresh invalid response and are not
            # expected to hash-match a historical repair prompt.
            fresh_repair_tags.append(tag)
            continue
        expected = archived_by_task[dataset].get(tag)
        if expected is None:
            new_primary_tags.append(tag)
        elif expected == entry.get("request_sha256"):
            matched.append(tag)
        else:
            mismatched.append(tag)
    actual_tags = {entry["tag"] for entry in calls}
    missing_primary = sorted(
        tag
        for dataset, archived in archived_by_task.items()
        for tag in archived
        if not tag.endswith("_a1")
        if tag not in actual_tags
    )
    archived_repair_tags_not_repeated = sorted(
        tag
        for dataset, archived in archived_by_task.items()
        for tag in archived
        if tag.endswith("_a1") and tag not in actual_tags
    )
    return {
        "fresh_request_count": len(calls),
        "archived_primary_prompt_hash_matches": len(matched),
        "archived_primary_prompt_hash_mismatches": mismatched,
        "missing_archived_primary_request_tags": missing_primary,
        "new_primary_request_tags_not_in_archive": new_primary_tags,
        "fresh_format_repair_tags": fresh_repair_tags,
        "archived_format_repair_tags_not_repeated": archived_repair_tags_not_repeated,
        "archived_replies_used": 0,
    }


def first_stage_run(manifest, output, workers, *, live):
    lineage = json_data(ROOT / "provenance/input_and_method_sources.json")["initial_assessments"]
    work = output / ".work"
    work.mkdir(exist_ok=True)
    panels, calls = {}, []
    for engine, lineage_name in (("standard", "standard"), ("assay_weighted", "assay_weighted")):
        datasets = [item["dataset"] for item in manifest if lineage[item["dataset"]]["engine"] == lineage_name]
        destination = work / f"panel_{engine}"
        arguments = [
            sys.executable, "-E", "-B", str(CODE / "panel_stage.py"), "--engine", engine,
            "--datasets", *datasets, "--workers", str(workers), "--output", str(destination),
        ]
        if live:
            arguments.append("--live")
        log_path = work / f"panel_{engine}.log"
        with log_path.open("x", encoding="utf-8") as log:
            completed = subprocess.run(arguments, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            raise RuntimeError(f"First-stage {engine} run failed. See {log_path}.")
        for dataset in datasets:
            panels[dataset] = json_data(destination / f"{dataset}.json")
        with gzip.open(destination / "request_audit.jsonl.gz", "rt", encoding="utf-8") as handle:
            calls.extend(json.loads(line) for line in handle)
    if not live and len(calls) != sum(entry["reply_count"] for entry in lineage.values()):
        raise ValueError("The first stage consumed a different number of recorded replies.")
    call_metadata = [entry["call"] or {} for entry in calls]
    return panels, {
        "recorded_attempts": len(calls),
        "request_hashes_verified": 0 if live else len(calls),
        "fresh_prompt_audit": audit_fresh_prompts(calls) if live else None,
        "truncations": sum(bool(call.get("truncated")) for call in call_metadata),
        "transport_retries_recorded": sum(len(call.get("retry_failures") or []) for call in call_metadata),
        "format_retries": sum(entry["tag"].endswith("_a1") for entry in calls),
        "response_models": sorted({call["response_model"] for call in call_metadata if call.get("response_model")}),
        "response_fingerprints": sorted({call["system_fingerprint"] for call in call_metadata if call.get("system_fingerprint")}),
    }


def audit_outputs(truth_by_task, predictions, gate, destination):
    predicted_by_task = group_rows(predictions, "dataset")
    gate_by_task = group_rows(gate, "dataset")
    task_metrics = []
    prediction_columns = {
        "candidate_prediction": "molactagent_prediction",
        "candidate_confidence": "molactagent_confidence",
        "review_label": "review_prediction",
    }
    public_predictions = [
        {
            prediction_columns.get(key, key): value
            for key, value in row.items()
        }
        for row in predictions
    ]
    public_gate = [
        {
            ("initial_prediction" if key == "first_stage_prediction" else
             "active_support_is_dense" if key == "support_dense" else
             "review_triggered" if key == "support_gate_triggered" else key):
            value
            for key, value in row.items()
        }
        for row in gate
    ]
    for dataset, truth in truth_by_task.items():
        rows = aligned(predicted_by_task[dataset], truth)
        final = [row["candidate_prediction"] for row in rows]
        scores = [
            float(row["candidate_confidence"]) if label == "active" else 1.0 - float(row["candidate_confidence"])
            for row, label in zip(rows, final, strict=True)
        ] if all(label in {"active", "inactive"} and row["candidate_confidence"] is not None
                 for row, label in zip(rows, final, strict=True)) else None
        task_metrics.append(headline(dataset, metrics(truth, final, scores)))
        aligned(gate_by_task[dataset], truth)

    write_csv(destination / "molecule_predictions.csv", public_predictions)
    write_csv(destination / "reference_support_audit.csv", public_gate)
    write_csv(destination / "task_metrics.csv", task_metrics)
    chembl = [row for row in task_metrics if row["dataset"].startswith("CHEMBL")]
    bslt = next(row for row in task_metrics if row["dataset"] == "BSLT16")
    summary = {
        "datasets": len(task_metrics),
        "molecules": sum(row["n"] for row in task_metrics),
        "seven_chembl_macro_balanced_accuracy": mean([row["balanced_accuracy"] for row in chembl]),
        "seven_chembl_macro_mcc": mean([row["mcc"] for row in chembl]),
        "bslt16_balanced_accuracy": bslt["balanced_accuracy"],
        "bslt16_mcc": bslt["mcc"],
        "abstentions": sum(row["abstentions"] for row in task_metrics),
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new output directory.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent first-stage judgments.")
    parser.add_argument("--live", action="store_true", help="Request new replies from the configured Magpie route.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    api_key = os.environ.get("MOLACTAGENT_API_KEY") if args.live else None
    if args.live and not api_key:
        parser.error("--live requires MOLACTAGENT_API_KEY.")
    if not args.live:
        sys.addaudithook(prevent_network)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json_data(ROOT / "data/input_manifest.json")
    truth = verify_inputs(manifest)
    first_stage, first_audit = first_stage_run(manifest, output, args.workers, live=args.live)
    print(f"Initial judgment attempts recorded: {first_audit['recorded_attempts']}.", flush=True)
    predictions, gate, review_audit = review_folds(manifest, first_stage, output, api_key=api_key)
    summary = audit_outputs(truth, predictions, gate, output)
    shutil.rmtree(output / ".work")
    compared = []
    summary_matched = None
    if not args.live:
        for name in REFERENCE_TABLES:
            compare_csv(REFERENCE_RESULTS / name, output / name)
            compared.append(name)
        compare_summary(json_data(REFERENCE_RESULTS / "summary.json"), summary)
        summary_matched = True
    report = {
        "mode": "fresh_api" if args.live else "offline_replay",
        "datasets": len(manifest), "molecules": len(predictions),
        "config": {"base_url": BASE_URL, "model_name": MODEL, "temperature": 0.0, "max_tokens": MAX_TOKENS},
        "initial_judgment_audit": first_audit, "evidence_review_audit": review_audit,
        "reviewed_queries": [
            {key: row[key] for key in ("dataset", "fold", "sample_id")}
            for row in gate if row["support_gate_triggered"]
        ],
        "reference_tables_matched": compared,
        "summary_matched": summary_matched,
        "reference_results_reproduced": (
            not args.live and compared == list(REFERENCE_TABLES) and summary_matched
        ),
        "results": summary,
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
