"""Apply a training-only support-sufficiency review to v013 panel calls.

The first-stage panel remains unchanged.  A fresh LLM reviews only queries
whose active panel call lacks a direct active exact-core/key-site match.  The
reviewer sees same-assay training measurements and the deterministic support
table, and makes the final binary activity decision.  No numerical threshold
or ML model assigns the label.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from molactagent.llm import LLMClient
from pairwise_llm import PairwiseReferenceJudge, safe_parse_json
from reference_llm import TASK_CONTEXT, ReferenceLLMClassifier, _fmt, tanimoto
from run_pairwise_llm import outer_train_indices
from run_reference_llm import ROUTE, write_json

DEFAULT_BASELINE = (
    ROOT
    / "results/improvement/20261208/rooted_site_candidate"
    / "CHEMBL1136170/CHEMBL1136170.json"
)
DEFAULT_MANIFEST = ROOT / "results/improvement/20261015/input_manifest.json"
DEFAULT_MEASUREMENTS = ROOT / "data/improvement/paper8/measurements.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="CHEMBL1136170")
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        required=True,
        help="zero-based folds selected before the live call",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--min-active-support-coverage",
        type=float,
        default=0.70,
        help=(
            "minimum inner-training active exact-site support coverage "
            "required before the support-absence gate is active"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-untriggered",
        action="store_true",
        help="record selected folds even when the support gate does not trigger",
    )
    return parser.parse_args()


def load_task(
    dataset: str,
    manifest_path: Path,
    measurements_path: Path,
):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next((entry for entry in manifest if entry["dataset"] == dataset), None)
    if item is None:
        raise ValueError(f"{dataset} is not in the frozen original-eight manifest.")
    frame = pd.read_csv(ROOT / item["path"])
    measurement_rows = (
        json.loads(measurements_path.read_text(encoding="utf-8"))
        .get(dataset, {})
        .get("rows", [])
    )
    pchembl = {
        row["canonical_smiles"]: row["pchembl_value"]
        for row in measurement_rows
        if row.get("pchembl_value") is not None
    }
    records = ReferenceLLMClassifier.records_from_frame(
        frame,
        pchembl_by_canonical=pchembl,
    )
    return frame, records


def active_support_coverage(
    records: list[Any],
    train_idx: list[int],
) -> float:
    """Estimate exact-site coverage of the training active class.

    Every training active is treated as a leave-one-out query.  This measures
    whether the active class has a dense local-support regime in which the
    absence of a direct active match is informative.  It does not use the
    held-out query's label.
    """
    groups = [record.canonical for record in records]
    active_indices = [
        idx for idx in train_idx if records[idx].label == "active"
    ]
    if not active_indices:
        return 0.0
    covered = 0
    for query_idx in active_indices:
        inner_train = [
            idx
            for idx in train_idx
            if groups[idx] != groups[query_idx]
        ]
        status = PairwiseReferenceJudge._local_site_support_status(
            records[query_idx],
            records,
            inner_train,
        )
        covered += int(bool(status["direct_active_match"]))
    return covered / len(active_indices)


def reference_rows(
    query_index: int,
    records: list[Any],
    train_idx: list[int],
    *,
    limit_per_class: int = 6,
) -> list[int]:
    query = records[query_index]
    selected: list[int] = []
    for label in ("active", "inactive"):
        candidates = [
            idx for idx in train_idx if records[idx].label == label
        ]
        candidates.sort(
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            )
        )
        selected.extend(candidates[:limit_per_class])
    return selected


def build_review_messages(
    dataset: str,
    records: list[Any],
    query_index: int,
    train_idx: list[int],
    support_status: dict[str, Any],
    support_text: str,
    first_stage_label: str,
    first_stage_confidence: float,
) -> list[dict[str, str]]:
    query = records[query_index]
    context = TASK_CONTEXT[dataset]
    refs = reference_rows(query_index, records, train_idx)
    ref_lines = []
    for idx in refs:
        ref = records[idx]
        ref_lines.append(
            f"- {ref.label}; pChEMBL={_fmt(ref.pchembl)}; "
            f"Tanimoto={_fmt(tanimoto(query.morgan, ref.morgan))}; "
            f"same_Murcko={bool(query.scaffold and ref.scaffold == query.scaffold)}; "
            f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}"
        )
    system = (
        "You are the final assay triage reviewer. A first-stage panel has "
        "proposed active. You must decide whether the query's exact local "
        "structural change is sufficiently supported by measured same-assay "
        "active evidence to promote it as active. Exact same-core/key-site "
        "active support is direct evidence. A core edit or an unseen R-group "
        "is only an extrapolation. Do not use known-drug identity, PPAR "
        "pharmacology, or general target associations. Use the measured "
        "same-assay references and the structural support table. Do not use "
        "the reference count as a vote. Return one JSON object only."
    )
    user = f"""TASK
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

QUERY
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
Properties: {json.dumps(query.descriptors, sort_keys=True)}

FIRST-STAGE PANEL
label={first_stage_label}; confidence={_fmt(first_stage_confidence)}
This is provisional and may be an extrapolation.

STRUCTURAL SUPPORT AUDIT
{support_text}

NEAREST MEASURED SAME-ASSAY REFERENCES
{chr(10).join(ref_lines)}

DECISION POLICY
Choose active only if the measured same-assay evidence directly covers the
query's local change. If the exact key site is unseen in the active class, or
the active proposal depends on a core edit, choose inactive unless a measured
matched pair directly supports the query's change. This is an operational
triage decision, not a claim that an unsupported molecule is intrinsically
inactive. If the exact key site is unseen in both classes, do not promote the
query to active from broad similarity alone.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive",
  "confidence": 0.0 to 1.0,
  "direct_active_support": "none or the exact reference/support",
  "decisive_reason": "one or two sentences"
}}
"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def validate_reply(raw: str, call: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if call.get("truncated") or call.get("finish_reason") == "length":
        return None, "response truncated at max_tokens"
    parsed = safe_parse_json(raw)
    if not isinstance(parsed, dict):
        return None, "response is not a JSON object"
    choice = parsed.get("choice")
    if choice not in {"active", "inactive"}:
        return None, "choice must be active or inactive"
    confidence = parsed.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None, "confidence must be numeric"
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return None, "confidence must be between 0 and 1"
    for key in ("direct_active_support", "decisive_reason"):
        if not isinstance(parsed.get(key), str):
            return None, f"{key} must be a string"
    parsed["confidence"] = confidence
    return parsed, None


def run_review(
    client: LLMClient,
    messages: list[dict[str, str]],
    *,
    tag: str,
    repeats: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = []
    for repeat in range(repeats):
        current = messages
        attempts = []
        final_error = None
        for attempt in range(2):
            raw = client.chat(
                messages=current,
                temperature=0.0,
                tag=f"{tag}:r{repeat}:a{attempt}",
                max_tokens=ROUTE["max_tokens"],
                response_format={"type": "json_object"},
            )
            call = dict(getattr(client, "last_call", None) or {})
            parsed, error = validate_reply(raw or "", call)
            attempts.append(
                {
                    "accepted": parsed is not None,
                    "error": error,
                    "call": call,
                    "raw_response": raw or "",
                }
            )
            if parsed is not None:
                records.append(
                    {
                        "repeat": repeat,
                        "parsed": parsed,
                        "attempts": attempts,
                    }
                )
                break
            final_error = error
            if attempt == 0:
                current = messages + [
                    {"role": "assistant", "content": raw or ""},
                    {
                        "role": "user",
                        "content": (
                            "The response was unusable: "
                            f"{error}. Return exactly one complete JSON object "
                            "with choice active or inactive, numeric confidence, "
                            "direct_active_support, and decisive_reason."
                        ),
                    },
                ]
        else:
            records.append(
                {
                    "repeat": repeat,
                    "parsed": None,
                    "attempts": attempts,
                    "error": final_error,
                }
            )

    valid = [record for record in records if record.get("parsed") is not None]
    counts = Counter(record["parsed"]["choice"] for record in valid)
    required = repeats // 2 + 1
    selected = None
    for label in ("active", "inactive"):
        if counts[label] >= required:
            selected = label
            break
    confidence = (
        float(
            np.mean(
                [
                    record["parsed"]["confidence"]
                    for record in valid
                    if record["parsed"]["choice"] == selected
                ]
            )
        )
        if selected is not None
        else 0.5
    )
    return records, {
        "requested_repeats": repeats,
        "valid_repeats": len(valid),
        "required_votes": required,
        "vote_counts": dict(counts),
        "selected_label": selected,
        "selected_confidence": confidence,
        "failed": selected is None,
    }


def full_metrics(
    truth: list[str],
    predictions: list[str],
    confidences: list[float],
) -> dict[str, Any]:
    truth_array = np.asarray(truth)
    pred_array = np.asarray(predictions)
    known = np.isin(pred_array, ["active", "inactive"])
    positive = truth_array == "active"
    active = pred_array == "active"
    inactive = pred_array == "inactive"
    tn, fp, fn, tp = confusion_matrix(
        positive,
        active,
        labels=[False, True],
    ).ravel()
    sensitivity = float(tp / (tp + fn)) if tp + fn else None
    specificity = float(tn / (tn + fp)) if tn + fp else None
    score = np.asarray(confidences, dtype=float)
    orientation = np.where(active, score, 1.0 - score)
    return {
        "n": len(truth_array),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "abstentions": int((~known).sum()),
        "coverage": float(known.mean()),
        "accuracy": float((truth_array == pred_array).mean()),
        "balanced_accuracy": float(np.mean([sensitivity, specificity])),
        "mcc": float(matthews_corrcoef(truth_array, pred_array)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision_active": (
            float(precision_score(positive, active, zero_division=0))
            if active.any()
            else None
        ),
        "f1_active": float(f1_score(positive, active, zero_division=0)),
        "f1_inactive": float(f1_score(~positive, inactive, zero_division=0)),
        "macro_f1": float(
            f1_score(
                positive,
                active,
                labels=[False, True],
                average="macro",
                zero_division=0,
            )
        ),
        "roc_auc": (
            float(roc_auc_score(positive, orientation))
            if len(set(truth)) == 2
            else None
        ),
        "average_precision": (
            float(average_precision_score(positive, orientation))
            if len(set(truth)) == 2
            else None
        ),
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    requests_dir = output / "requests"
    requests_dir.mkdir()

    frame, records = load_task(args.dataset, args.manifest, args.measurements)
    baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))
    baseline_by_fold = {int(row["fold"]): row for row in baseline}
    if set(baseline_by_fold) != set(range(len(records))):
        raise ValueError("Baseline folds do not match the frozen task records.")

    selected = sorted(set(args.folds))
    if any(fold < 0 or fold >= len(records) for fold in selected):
        raise ValueError("A selected fold is outside the task range.")

    client = LLMClient(
        api_key=ROUTE["api_key"],
        base_url=ROUTE["base_url"],
        model_name=ROUTE["model_name"],
        max_retries=args.max_retries,
        temperature=0.0,
        timeout=args.timeout,
        max_tokens=ROUTE["max_tokens"],
    )
    preflight = client.ping(timeout=args.timeout)
    if not preflight.get("ok"):
        raise RuntimeError(f"API preflight failed: {preflight}")

    review_rows = []
    for fold in selected:
        baseline_row = baseline_by_fold[fold]
        train_idx = outer_train_indices(
            [record.canonical for record in records],
            fold,
        )
        coverage = active_support_coverage(records, train_idx)
        support_status = PairwiseReferenceJudge._local_site_support_status(
            records[fold],
            records,
            train_idx,
        )
        support_text = PairwiseReferenceJudge._local_site_support_evidence(
            records[fold],
            records,
            train_idx,
        )
        trigger = (
            coverage >= args.min_active_support_coverage
            and baseline_row["llm_label"] == "active"
            and not support_status["direct_active_match"]
        )
        row = {
            "fold": fold,
            "sample_id": baseline_row["sample_id"],
            "true": baseline_row["true"],
            "v013_label": baseline_row["llm_label"],
            "v013_confidence": baseline_row.get("llm_confidence"),
            "active_support_coverage": coverage,
            "support_status": support_status,
            "support_text": support_text,
            "triggered": trigger,
        }
        if not trigger:
            if not args.allow_untriggered:
                raise ValueError(
                    f"{row['sample_id']} does not meet the support-triage gate."
                )
            row.update(
                {
                    "triage_label": None,
                    "triage_confidence": None,
                    "final_label": baseline_row["llm_label"],
                    "review_records": [],
                    "aggregation": None,
                }
            )
            review_rows.append(row)
            continue

        messages = build_review_messages(
            args.dataset,
            records,
            fold,
            train_idx,
            support_status,
            support_text,
            baseline_row["llm_label"],
            float(baseline_row.get("llm_confidence") or 0.5),
        )
        records_for_review, aggregation = run_review(
            client,
            messages,
            tag=f"{args.dataset}:{fold}:support_triage",
            repeats=args.repeats,
        )
        label = aggregation["selected_label"]
        row.update(
            {
                "triage_label": label,
                "triage_confidence": aggregation["selected_confidence"],
                "final_label": label if label is not None else "Uncertain",
                "review_records": records_for_review,
                "aggregation": aggregation,
                "messages": messages,
            }
        )
        review_rows.append(row)
        print(
            f"{args.dataset} {row['sample_id']} fold={fold}: "
            f"v013={row['v013_label']} -> triage={row['final_label']}",
            flush=True,
        )

    final_by_fold = {
        int(row["fold"]): row["llm_label"]
        for row in baseline
    }
    confidence_by_fold = {
        int(row["fold"]): float(row.get("llm_confidence") or 0.5)
        for row in baseline
    }
    for row in review_rows:
        final_by_fold[int(row["fold"])] = row["final_label"]
        confidence_by_fold[int(row["fold"])] = float(
            row["triage_confidence"]
            if row["triage_confidence"] is not None
            else row["v013_confidence"]
            or 0.5
        )

    ordered_folds = sorted(final_by_fold)
    truth = [str(baseline_by_fold[fold]["true"]) for fold in ordered_folds]
    v013_labels = [str(baseline_by_fold[fold]["llm_label"]) for fold in ordered_folds]
    final_labels = [str(final_by_fold[fold]) for fold in ordered_folds]
    final_confidences = [confidence_by_fold[fold] for fold in ordered_folds]

    v013_metrics = full_metrics(
        truth,
        v013_labels,
        [float(baseline_by_fold[fold].get("llm_confidence") or 0.5) for fold in ordered_folds],
    )
    candidate_metrics = full_metrics(truth, final_labels, final_confidences)

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", *candidate_metrics.keys()],
        )
        writer.writeheader()
        writer.writerow({"method": "v013_panel", **v013_metrics})
        writer.writerow({"method": "v013_plus_support_triage", **candidate_metrics})

    prediction_rows = []
    for fold in ordered_folds:
        baseline_row = baseline_by_fold[fold]
        candidate_label = final_by_fold[fold]
        prediction_rows.append(
            {
                "fold": fold,
                "sample_id": baseline_row["sample_id"],
                "true": baseline_row["true"],
                "v013_label": baseline_row["llm_label"],
                "triage_label": next(
                    (
                        row["triage_label"]
                        for row in review_rows
                        if int(row["fold"]) == fold
                    ),
                    None,
                ),
                "final_label": candidate_label,
                "correct_v013": baseline_row["llm_label"] == baseline_row["true"],
                "correct_final": candidate_label == baseline_row["true"],
            }
        )
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    for row in review_rows:
        path = requests_dir / f"fold-{int(row['fold']):05d}.json"
        write_json(
            path,
            {
                "fold": row["fold"],
                "sample_id": row["sample_id"],
                "active_support_coverage": row["active_support_coverage"],
                "support_status": row["support_status"],
                "support_text": row["support_text"],
                "messages": row.get("messages"),
                "reviews": row["review_records"],
                "aggregation": row["aggregation"],
            },
        )

    call_log = client.call_log
    summary = {
        "status": "complete",
        "dataset": args.dataset,
        "scope": (
            "Preselected support-gated folds only; not a full-task result "
            "unless every fold is passed through the same final evaluator."
        ),
        "selected_folds": selected,
        "triggered": [
            {"fold": row["fold"], "sample_id": row["sample_id"]}
            for row in review_rows
            if row["triggered"]
        ],
        "route": {
            "base_url": ROUTE["base_url"],
            "api_key": "<configured>",
            "model_name": ROUTE["model_name"],
            "max_tokens": ROUTE["max_tokens"],
            "temperature": 0.0,
            "actual_backend_disclosed": False,
        },
        "settings": {
            "repeats": args.repeats,
            "max_workers": args.max_workers,
            "max_retries": args.max_retries,
            "timeout_seconds": args.timeout,
            "first_stage": "frozen v013/v012 CHEMBL1136170 panel output",
            "gate": (
                "inner-training active exact-site coverage >= "
                f"{args.min_active_support_coverage:.2f}, first-stage active, "
                "and no direct active exact-core/key-site support"
            ),
            "min_active_support_coverage": args.min_active_support_coverage,
            "final_decision": "fresh LLM support-sufficiency reviewer",
        },
        "baseline_path": str(args.baseline_json),
        "route_preflight": preflight,
        "calls": len(call_log),
        "call_audit": {
            "truncations": sum(bool(call.get("truncated")) for call in call_log),
            "http_retry_events": sum(
                len(call.get("retry_failures") or []) for call in call_log
            ),
            "response_models": sorted(
                {
                    str(call["response_model"])
                    for call in call_log
                    if call.get("response_model") is not None
                }
            ),
            "final_errors": sum(
                len(record.get("attempts", [])) >= 2
                and record.get("parsed") is None
                for row in review_rows
                for record in row["review_records"]
            ),
        },
        "call_log": call_log,
        "metrics": {
            "v013_panel": v013_metrics,
            "v013_plus_support_triage": candidate_metrics,
        },
        "limitations": [
            "This is a preselected diagnostic screen, not a full-task or eight-task candidate.",
            "The gate and reviewer policy were introduced after observing v013 errors.",
            "The actual Magpie backend was not disclosed.",
        ],
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
