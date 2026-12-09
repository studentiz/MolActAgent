"""Replay the complete v016 benchmark or collect new responses using the same protocol."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from evaluation import (
    BASELINES, aligned, compare_csv, csv_rows, group_rows, headline,
    json_data, load_models, metrics, outcome, write_csv,
)
from panel_stage import BASE_URL, MAX_TOKENS, MODEL, prevent_network
from support_stage import run as review_folds
from refit_ml import refit

FROZEN = ROOT / "results/v016"
FROZEN_TABLES = (
    "molecule_predictions.csv", "support_density_audit.csv", "original8_task_metrics.csv",
    "task_comparison.csv", "candidate_vs_broader_ml_audit.csv", "full_metrics_audit.csv",
)


def verify_inputs(manifest: list[dict]) -> dict[str, list[str]]:
    if len({item["dataset"] for item in manifest}) != 8 or sum(item["n"] for item in manifest) != 154:
        raise ValueError("Expected the original eight tasks and 154 molecules.")
    truth = {}
    for item in manifest:
        path = (ROOT / item["path"]).resolve()
        if not path.is_relative_to(ROOT / "data"):
            raise ValueError(f"Input leaves the milestone directory: {item['path']}")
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
            # Repair prompts depend on the fresh invalid response and are not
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
    lineage = json_data(ROOT / "provenance/input_and_checkpoint_sources.json")["first_stage"]
    panels, calls = {}, []
    for engine, lineage_name in (("classic", "classic"), ("adaptive", "adaptive")):
        datasets = [item["dataset"] for item in manifest if lineage[item["dataset"]]["engine"] == lineage_name]
        destination = output / f"panel_{engine}"
        arguments = [
            sys.executable, "-E", "-B", str(CODE / "panel_stage.py"), "--engine", engine,
            "--datasets", *datasets, "--workers", str(workers), "--output", str(destination),
        ]
        if live:
            arguments.append("--live")
        log_path = output / f"panel_{engine}.log"
        with log_path.open("x", encoding="utf-8") as log:
            completed = subprocess.run(arguments, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            raise RuntimeError(f"First-stage {engine} run failed. See {log_path}.")
        for dataset in datasets:
            panels[dataset] = json_data(destination / f"{dataset}.json")
        with gzip.open(destination / "request_audit.jsonl.gz", "rt", encoding="utf-8") as handle:
            calls.extend(json.loads(line) for line in handle)
    if not live and len(calls) != sum(entry["reply_count"] for entry in lineage.values()):
        raise ValueError("The first stage consumed a different number of historical replies.")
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


def audit_outputs(truth_by_task, first_stage, predictions, gate, destination):
    candidates = load_models(truth_by_task)
    archived_v012 = {row["dataset"]: row for row in csv_rows(BASELINES / "v012_task_metrics.csv")}
    predicted_by_task = group_rows(predictions, "dataset")
    gate_by_task = group_rows(gate, "dataset")
    full, task_metrics, comparison, broader, model_audit = [], [], [], [], []
    chosen_models = {}
    for dataset, truth in truth_by_task.items():
        rows = aligned(predicted_by_task[(dataset,)], truth)
        panel = aligned(first_stage[dataset], truth)
        gate_rows = aligned(gate_by_task[(dataset,)], truth)
        final = [row["candidate_prediction"] for row in rows]
        scores = [
            float(row["candidate_confidence"]) if label == "active" else 1.0 - float(row["candidate_confidence"])
            for row, label in zip(rows, final, strict=True)
        ] if all(label in {"active", "inactive"} and row["candidate_confidence"] is not None
                 for row, label in zip(rows, final, strict=True)) else None
        first_labels = [row["llm_label"] for row in panel]
        gate_control = [
            "inactive" if row["support_gate_triggered"] else original
            for row, original in zip(gate_rows, first_labels, strict=True)
        ]
        similarity_vote = [row["panel_no_llm_label"] for row in panel]
        strongest = max(candidates[dataset], key=lambda model: model.metrics["balanced_accuracy"])
        nested = next(model for model in candidates[dataset] if model.method == "nested_selector/inner_selected_all")
        chosen_models[dataset] = {"strongest_ml": strongest, "nested_selector_ml": nested}
        evaluated = {
            "v016": metrics(truth, final, scores),
            "v016_gate_without_reviewer": metrics(truth, gate_control),
            "v013_first_stage": metrics(truth, first_labels),
            "same_panel_similarity_vote": metrics(truth, similarity_vote),
            "strongest_ml": strongest.metrics,
            "nested_selector_ml": nested.metrics,
        }
        full.extend({"dataset": dataset, "system": system, **values} for system, values in evaluated.items())
        task = headline(dataset, evaluated["v016"])
        task_metrics.append(task)
        gain_nested = task["balanced_accuracy"] - nested.metrics["balanced_accuracy"]
        gain_broader = task["balanced_accuracy"] - strongest.metrics["balanced_accuracy"]
        earlier = archived_v012[dataset]
        comparison.append({
            **task, "v012_bacc": earlier["candidate_balanced_accuracy"], "v012_mcc": earlier["candidate_mcc"],
            "nested_ml_bacc": nested.metrics["balanced_accuracy"], "delta_bacc_vs_nested_ml": gain_nested,
            "panel_no_llm_bacc": evaluated["same_panel_similarity_vote"]["balanced_accuracy"],
            "delta_bacc_vs_v012": task["balanced_accuracy"] - float(earlier["candidate_balanced_accuracy"]),
            "win_tie_loss_vs_nested_ml": outcome(gain_nested),
        })
        broader.append({
            "dataset": dataset, "candidate_bacc": task["balanced_accuracy"],
            "ml_bacc": strongest.metrics["balanced_accuracy"], "ml_mcc": strongest.metrics["mcc"],
            "ml_method": strongest.method, "ml_collection": strongest.collection, "ml_source": strongest.source,
            "delta": gain_broader, "outcome": outcome(gain_broader),
        })
        model_audit.extend({
            "dataset": dataset, "method": model.method, "collection": model.collection,
            "archived_source": model.source, **model.metrics,
        } for model in candidates[dataset])
    for name, table in {
        "molecule_predictions.csv": predictions,
        "support_density_audit.csv": gate,
        "original8_task_metrics.csv": task_metrics,
        "task_comparison.csv": comparison,
        "candidate_vs_broader_ml_audit.csv": broader,
        "full_metrics_audit.csv": full,
        "ml_candidate_metrics.csv": model_audit,
    }.items():
        write_csv(destination / name, table)
    chembl = [row for row in task_metrics if row["dataset"].startswith("CHEMBL")]
    bslt = next(row for row in task_metrics if row["dataset"] == "BSLT16")
    wins = Counter(row["outcome"] for row in broader)
    summary = {
        "seven_chembl_macro_balanced_accuracy": mean([row["balanced_accuracy"] for row in chembl]),
        "seven_chembl_macro_mcc": mean([row["mcc"] for row in chembl]),
        "bslt16_balanced_accuracy": bslt["balanced_accuracy"], "bslt16_mcc": bslt["mcc"],
        "wins": wins["win"], "ties": wins["tie"], "losses": wins["loss"],
        "abstentions": sum(row["abstentions"] for row in task_metrics),
        "baseline_comparison_rows": len(model_audit),
        "minimum_delta_balanced_accuracy": min(row["delta"] for row in broader),
    }
    return summary, chosen_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new output directory.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent first-stage judgments.")
    parser.add_argument("--live", action="store_true", help="Request new replies from the original Magpie route.")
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
    print(f"First-stage attempts recorded: {first_audit['recorded_attempts']}.", flush=True)
    predictions, gate, review_audit = review_folds(manifest, first_stage, output, api_key=api_key)
    summary, comparators = audit_outputs(truth, first_stage, predictions, gate, output)
    compared = []
    if not args.live:
        for name in FROZEN_TABLES:
            compare_csv(FROZEN / name, output / name)
            compared.append(name)
    refits = refit(manifest, comparators, output)
    report = {
        "mode": "fresh_api" if args.live else "offline_replay",
        "datasets": len(manifest), "molecules": len(predictions),
        "config": {"base_url": BASE_URL, "model_name": MODEL, "temperature": 0.0, "max_tokens": MAX_TOKENS},
        "first_stage_audit": first_audit, "reviewer_audit": review_audit,
        "triggered_folds": [
            {key: row[key] for key in ("dataset", "fold", "sample_id")}
            for row in gate if row["support_gate_triggered"]
        ],
        "matched_frozen_tables": compared, "verified_ml_refit_rows": refits,
        "archived_result_reproduced": not args.live and compared == list(FROZEN_TABLES),
        "results": summary,
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
