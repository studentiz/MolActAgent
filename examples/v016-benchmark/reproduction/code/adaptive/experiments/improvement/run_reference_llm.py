"""Run the reference-panel LLM classifier and its no-LLM control."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from reference_llm import (
    CLASSES,
    FoldResult,
    ReferenceLLMClassifier,
    ViewJudgement,
)
from molactagent.llm import LLMClient
from auxiliary_measurements import load_auxiliary

RUN = ROOT / "results/improvement/20261119/reference_llm"
MANIFEST = ROOT / "results/improvement/20261015/input_manifest.json"
MEASUREMENTS = ROOT / "data/improvement/paper8/measurements.json"
ROUTE = {
    "base_url": "http://127.0.0.1:3425/v1",
    "api_key": None,
    "model_name": "group/deepseek-free",
    "max_tokens": 16384,
}
STRATEGY_BY_VIEW = {
    "maccs": "nearest",
    "morgan": "matched_pair",
    "descriptor": "property_boundary",
}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )
    tmp.replace(path)


def metrics(truth: list[str], pred: list[str]) -> dict:
    truth_arr = np.asarray(truth)
    pred_arr = np.asarray(pred)
    known = np.isin(pred_arr, CLASSES)
    tp = int(np.sum((truth_arr == "active") & (pred_arr == "active")))
    tn = int(np.sum((truth_arr == "inactive") & (pred_arr == "inactive")))
    fp = int(np.sum((truth_arr == "inactive") & (pred_arr == "active")))
    fn = int(np.sum((truth_arr == "active") & (pred_arr == "inactive")))
    abstain_active = int(np.sum((truth_arr == "active") & ~known))
    abstain_inactive = int(np.sum((truth_arr == "inactive") & ~known))
    return {
        "n": len(truth_arr),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "abstain_active": abstain_active,
        "abstain_inactive": abstain_inactive,
        "abstentions": abstain_active + abstain_inactive,
        "coverage": float(known.mean()),
        "mcc": float(matthews_corrcoef(truth_arr, pred_arr)),
        "decisive_only_mcc": (
            float(matthews_corrcoef(truth_arr[known], pred_arr[known]))
            if known.any() and len(set(truth_arr[known])) > 1
            else None
        ),
    }


def judgement_to_dict(j: ViewJudgement) -> dict:
    return {
        "view": j.view,
        "label": j.label,
        "confidence": j.confidence,
        "parsed_ok": j.parsed_ok,
        "error": j.error,
        "parsed": j.parsed,
        "raw_response": j.raw_response,
        "call": j.call,
    }


def fold_to_dict(fold: FoldResult) -> dict:
    return {
        "dataset": fold.dataset,
        "fold": fold.fold,
        "sample_id": fold.sample_id,
        "true": fold.true,
        "llm_label": fold.llm_label,
        "llm_confidence": fold.llm_confidence,
        "llm_views": [judgement_to_dict(j) for j in fold.llm_views],
        "llm_adjudication": fold.llm_adjudication,
        "no_llm_label": fold.no_llm_label,
        "no_llm_confidence": fold.no_llm_confidence,
        "no_llm_pchembl_label": fold.no_llm_pchembl_label,
        "no_llm_pchembl_confidence": fold.no_llm_pchembl_confidence,
        "no_llm_pchembl_estimate": fold.no_llm_pchembl_estimate,
        "no_llm_views": fold.no_llm_views,
        "retrieval": fold.retrieval,
        "flags": fold.flags,
    }


def build_fold_jobs(
    dataset: str,
    records,
    molecule_groups: list[str],
    classifier: ReferenceLLMClassifier,
    folds: list[int],
) -> tuple[dict[int, dict], list[tuple[int, str, list[dict]]]]:
    prepared: dict[int, dict] = {}
    jobs: list[tuple[int, str, list[dict]]] = []
    for fold in folds:
        train_idx = [
            i
            for i in range(len(records))
            if molecule_groups[i] != molecule_groups[fold]
        ]
        views = classifier.retrieve(records, fold, train_idx)
        no_llm_views = {
            name: classifier.no_llm_view(records, view)
            for name, view in views.items()
        }
        retrieval = {
            name: {
                "panel": view.panel,
                "panel_labels": {
                    str(i): records[i].label for i in view.panel
                },
                "panel_scores": {
                    str(i): view.panel_scores[i] for i in view.panel
                },
                "top_scores": {
                    str(i): score for i, score in view.query_scores[:10]
                },
            }
            for name, view in views.items()
        }
        prepared[fold] = {
            "train_idx": train_idx,
            "views": views,
            "no_llm_views": no_llm_views,
            "retrieval": retrieval,
        }
        for view_name, view in views.items():
            messages = classifier.build_view_prompt(
                dataset,
                records,
                fold,
                train_idx,
                view,
                strategy=STRATEGY_BY_VIEW.get(view_name, "balanced"),
            )
            jobs.append((fold, view_name, messages))
    return prepared, jobs


def evaluate_task(
    dataset: str,
    records,
    molecule_groups: list[str],
    classifier: ReferenceLLMClassifier,
    *,
    max_workers: int,
    smoke: int | None,
    dry_run: bool,
) -> tuple[list[FoldResult], list[dict]]:
    folds = []
    seen_groups = set()
    for fold in range(len(records)):
        group = molecule_groups[fold]
        if group not in seen_groups:
            seen_groups.add(group)
            folds.append(fold)
    if smoke is not None:
        folds = folds[:smoke]
    prepared, jobs = build_fold_jobs(
        dataset,
        records,
        molecule_groups,
        classifier,
        folds,
    )
    judgements: dict[tuple[int, str], ViewJudgement] = {}
    call_audit: list[dict] = []

    if dry_run:
        for fold, view_name, messages in jobs:
            judgements[(fold, view_name)] = ViewJudgement(
                view=view_name,
                label="Unknown",
                confidence=0.0,
                parsed={"dry_run": True},
                raw_response="",
                call={
                    "dry_run": True,
                    "prompt_chars": sum(len(m["content"]) for m in messages),
                },
                parsed_ok=False,
                error="dry_run",
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    classifier.judge_view,
                    messages,
                    tag=f"{dataset}:{fold}:{view_name}",
                ): (fold, view_name)
                for fold, view_name, messages in jobs
            }
            for future in as_completed(future_map):
                fold, view_name = future_map[future]
                judgement = future.result()
                judgements[(fold, view_name)] = judgement
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "view": view_name,
                        **judgement.call,
                        "parsed_ok": judgement.parsed_ok,
                        "error": judgement.error,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{len(records)} {view_name}: "
                    f"{judgement.label} ({judgement.confidence:.2f})"
                    + (f" ERROR={judgement.error}" if judgement.error else ""),
                    flush=True,
                )

    adjudications: dict[int, tuple[dict | None, str | None]] = {}
    adjudication_folds: list[int] = []
    for fold in folds:
        item = prepared[fold]
        view_order = list(item["views"].keys())
        fold_judgements = [judgements[(fold, name)] for name in view_order]
        labels = [
            j.label
            for j in fold_judgements
            if j.parsed_ok and j.label in CLASSES
        ]
        if not dry_run and len(set(labels)) > 1:
            adjudication_folds.append(fold)
    if adjudication_folds:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    classifier.adjudicate,
                    dataset,
                    records[fold],
                    [
                        judgements[(fold, name)]
                        for name in prepared[fold]["views"].keys()
                    ],
                    tag=f"{dataset}:{fold}:adjudicate",
                ): fold
                for fold in adjudication_folds
            }
            for future in as_completed(future_map):
                fold = future_map[future]
                adjudication, error = future.result()
                adjudications[fold] = (adjudication, error)
                print(
                    f"{dataset} fold {fold + 1}/{len(records)} adjudicate: "
                    f"{(adjudication or {}).get('label', 'FAILED')}"
                    + (f" ERROR={error}" if error else ""),
                    flush=True,
                )

    results: list[FoldResult] = []
    for fold in folds:
        item = prepared[fold]
        view_order = list(item["views"].keys())
        fold_judgements = [judgements[(fold, name)] for name in view_order]
        labels = [
            j.label
            for j in fold_judgements
            if j.parsed_ok and j.label in CLASSES
        ]
        adjudication, adjudication_error = adjudications.get(
            fold, (None, None)
        )
        flags: list[str] = []
        if dry_run:
            llm_label, llm_conf = "Inconclusive", 0.0
        elif not labels:
            llm_label, llm_conf, flags = classifier.aggregate_views(fold_judgements)
        elif len(set(labels)) == 1:
            llm_label, llm_conf, flags = classifier.aggregate_views(fold_judgements)
        else:
            if adjudication is None:
                llm_label, llm_conf, agg_flags = classifier.aggregate_views(
                    fold_judgements
                )
                flags.extend(agg_flags)
                flags.append("adjudication_failed")
                if adjudication_error:
                    flags.append(
                        f"adjudication_error:{adjudication_error[:120]}"
                    )
            else:
                llm_label = (
                    adjudication["label"]
                    if adjudication["label"] in CLASSES
                    else "Inconclusive"
                )
                llm_conf = float(adjudication.get("confidence", 0.0))
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "view": "adjudicate",
                        **adjudication.get("_call", {}),
                        "parsed_ok": True,
                        "error": None,
                    }
                )

        if any(
            (j.call or {}).get("truncated") for j in fold_judgements
        ) or (
            adjudication
            and (adjudication.get("_call", {}) or {}).get("truncated")
        ):
            flags.append("truncated_response")
        if any(not j.parsed_ok for j in fold_judgements):
            flags.append("view_parse_failure")

        no_llm_label, no_llm_conf = classifier.aggregate_no_llm(
            item["no_llm_views"]
        )
        (
            no_llm_pchembl_label,
            no_llm_pchembl_conf,
            no_llm_pchembl_estimate,
        ) = classifier.aggregate_no_llm_pchembl(item["no_llm_views"])
        results.append(
            FoldResult(
                dataset=dataset,
                fold=fold,
                sample_id=f"C{fold + 1:02d}",
                true=records[fold].label,
                llm_label=llm_label,
                llm_confidence=llm_conf,
                llm_views=fold_judgements,
                llm_adjudication=adjudication,
                no_llm_label=no_llm_label,
                no_llm_confidence=no_llm_conf,
                no_llm_pchembl_label=no_llm_pchembl_label,
                no_llm_pchembl_confidence=no_llm_pchembl_conf,
                no_llm_pchembl_estimate=no_llm_pchembl_estimate,
                no_llm_views=item["no_llm_views"],
                retrieval=item["retrieval"],
                flags=flags,
            )
        )
    group_members: dict[str, list[int]] = {}
    for fold in range(len(records)):
        group_members.setdefault(molecule_groups[fold], []).append(fold)
    expanded_results = []
    for result in results:
        for member in group_members[molecule_groups[result.fold]]:
            expanded_results.append(
                replace(
                    result,
                    fold=member,
                    sample_id=f"C{member + 1:02d}",
                    true=records[member].label,
                )
            )
    return expanded_results, call_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--smoke", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--k-per-class", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    started = time.time()
    manifest = json.loads(MANIFEST.read_text())
    measurement_data = (
        json.loads(MEASUREMENTS.read_text()) if MEASUREMENTS.exists() else {}
    )
    wanted = set(args.datasets or [item["dataset"] for item in manifest])

    llm = LLMClient(
        api_key=ROUTE["api_key"],
        base_url=ROUTE["base_url"],
        model_name=ROUTE["model_name"],
        max_retries=4,
        retry_delay=2.0,
        temperature=0.0,
        timeout=180.0,
        max_tokens=ROUTE["max_tokens"],
    )
    classifier = ReferenceLLMClassifier(
        llm,
        k_per_class=args.k_per_class,
        max_tokens=ROUTE["max_tokens"],
        temperature=0.0,
        response_format=not args.no_response_format,
    )
    preflight = None
    if not args.dry_run:
        preflight = llm.ping(timeout=30.0)
        if not preflight.get("ok"):
            raise RuntimeError(f"LLM preflight failed: {preflight}")
        print(f"preflight: {preflight}", flush=True)

    all_results: list[FoldResult] = []
    all_calls: list[dict] = []
    for item in manifest:
        dataset = item["dataset"]
        if dataset not in wanted:
            continue
        frame = pd.read_csv(ROOT / item["path"])
        measured = measurement_data.get(dataset, {}).get("rows", [])
        pchembl_map = {
            row["canonical_smiles"]: row["pchembl_value"]
            for row in measured
            if row.get("pchembl_value") is not None
        }
        records = classifier.records_from_frame(
            frame,
            pchembl_by_canonical=pchembl_map,
            auxiliary_by_canonical=load_auxiliary(dataset),
        )
        if len(records) != item["n"]:
            raise ValueError(f"Row-count mismatch for {dataset}")
        molecule_groups = [
            Chem.MolToSmiles(record.mol, isomericSmiles=True)
            for record in records
        ]
        results, call_audit = evaluate_task(
            dataset,
            records,
            molecule_groups,
            classifier,
            max_workers=args.max_workers,
            smoke=args.smoke,
            dry_run=args.dry_run,
        )
        all_results.extend(results)
        all_calls.extend(call_audit)
        write_json(
            args.output / f"{dataset}.json",
            [fold_to_dict(result) for result in results],
        )

    rows = []
    for result in all_results:
        rows.append(
            {
                "dataset": result.dataset,
                "fold": result.fold,
                "sample_id": result.sample_id,
                "true": result.true,
                "llm_label": result.llm_label,
                "llm_confidence": result.llm_confidence,
                "no_llm_label": result.no_llm_label,
                "no_llm_confidence": result.no_llm_confidence,
                "no_llm_pchembl_label": result.no_llm_pchembl_label,
                "no_llm_pchembl_confidence": result.no_llm_pchembl_confidence,
                "no_llm_pchembl_estimate": result.no_llm_pchembl_estimate,
                "view_labels": json.dumps(
                    {j.view: j.label for j in result.llm_views},
                    sort_keys=True,
                ),
                "view_confidences": json.dumps(
                    {j.view: j.confidence for j in result.llm_views},
                    sort_keys=True,
                ),
                "flags": json.dumps(result.flags),
            }
        )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(args.output / "predictions.csv", index=False)

    metric_rows = []
    for dataset, frame in predictions.groupby("dataset", sort=True):
        for method, col in (
            ("reference_llm", "llm_label"),
            ("reference_no_llm", "no_llm_label"),
            ("reference_no_llm_pchembl", "no_llm_pchembl_label"),
        ):
            metric_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    **metrics(frame["true"].tolist(), frame[col].tolist()),
                }
            )
    metric_frame = pd.DataFrame(metric_rows)
    metric_frame.to_csv(args.output / "metrics.csv", index=False)
    write_json(
        args.output / "summary.json",
        {
            "status": "dry_run" if args.dry_run else "complete",
            "route": {**ROUTE, "api_key": "<configured>"},
            "preflight": preflight,
            "settings": {
                "outer": "leave-one-canonical-molecule-group-out",
                "k_per_class": args.k_per_class,
                "views": ["maccs", "morgan", "descriptor"],
                "strategies": STRATEGY_BY_VIEW,
                "temperature": 0.0,
                "max_tokens": ROUTE["max_tokens"],
                "response_format": not args.no_response_format,
                "max_workers": args.max_workers,
            },
            "elapsed_seconds": round(time.time() - started, 2),
            "llm_stats": llm.stats,
            "throttle_count": llm.throttle_count,
            "n_calls": len(llm.call_log),
            "n_truncated": sum(
                bool(call.get("truncated")) for call in llm.call_log
            ),
            "response_models": sorted(
                {
                    str(call.get("response_model"))
                    for call in llm.call_log
                    if call.get("response_model") is not None
                }
            ),
            "metrics": metric_rows,
            "call_audit": all_calls,
        },
    )
    print(metric_frame.to_string(index=False), flush=True)
    print(f"llm stats: {llm.stats}", flush=True)


if __name__ == "__main__":
    main()
