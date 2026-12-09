"""Run pairwise LLM reference judging and its no-LLM control."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from molactagent.llm import LLMClient
from auxiliary_measurements import AUX_ASSAYS, load_auxiliary
from pairwise_llm import FinalChoice, PairChoice, PairwiseReferenceJudge
from reference_llm import CLASSES, ReferenceLLMClassifier, tanimoto
from run_reference_llm import ROUTE, metrics, write_json

RUN = ROOT / "results/improvement/20261119/pairwise_llm"
MANIFEST = ROOT / "results/improvement/20261015/input_manifest.json"
MEASUREMENTS = ROOT / "data/improvement/paper8/measurements.json"
EXTRA = ROOT / "data/improvement/extra_refs"
PILOT_FOLD_INDICES: list[int] | None = None


def choice_to_dict(choice: PairChoice) -> dict:
    return {
        "pair_id": choice.pair_id,
        "active_ref": choice.active_ref,
        "inactive_ref": choice.inactive_ref,
        "choice": choice.choice,
        "confidence": choice.confidence,
        "parsed_ok": choice.parsed_ok,
        "error": choice.error,
        "parsed": choice.parsed,
        "raw_response": choice.raw_response,
        "call": choice.call,
        "active_side": choice.active_side,
    }


def final_to_dict(choice) -> dict:
    return {
        "label": choice.label,
        "confidence": choice.confidence,
        "parsed_ok": choice.parsed_ok,
        "error": choice.error,
        "parsed": choice.parsed,
        "raw_response": choice.raw_response,
        "call": choice.call,
    }


def aggregate_panel_results(results: list[FinalChoice]) -> FinalChoice | None:
    if not results:
        return None
    weights = {label: 0.0 for label in CLASSES}
    parsed_labels = []
    parsed_confidences = []
    for result in results:
        if result.parsed_ok and result.label in weights:
            weights[result.label] += max(result.confidence, 1e-6)
            parsed_labels.append(result.label)
            parsed_confidences.append(result.confidence)
    if not any(weights.values()) or weights["active"] == weights["inactive"]:
        label = "Inconclusive"
        confidence = 0.0
    else:
        counts = {name: parsed_labels.count(name) for name in CLASSES}
        top_count = max(counts.values())
        top_labels = [name for name in CLASSES if counts[name] == top_count]
        if len(top_labels) == 1:
            label = top_labels[0]
            label_confidences = [
                result.confidence
                for result in results
                if result.parsed_ok and result.label == label
            ]
            confidence = (
                float(np.mean(label_confidences))
                if label_confidences
                else 0.0
            )
        else:
            label = max(weights, key=weights.get)
            confidence = weights[label] / sum(weights.values())
        if len(set(parsed_labels)) == 1 and parsed_confidences:
            confidence = float(np.mean(parsed_confidences))
    first = results[0]
    return FinalChoice(
        label=label,
        confidence=confidence,
        parsed=first.parsed,
        raw_response=first.raw_response,
        call=first.call,
        parsed_ok=True,
        error=None,
    )


def aggregate_pair_choices(
    judge: PairwiseReferenceJudge,
    choices: dict[tuple[int, int, int], PairChoice],
    fold: int,
    n_pairs: int,
    repeats: int,
) -> tuple[str, list[PairChoice]]:
    pair_choices = []
    for pair_id in range(n_pairs):
        repeats_for_pair = [
            choices[(fold, pair_id, repeat)] for repeat in range(repeats)
        ]
        pair_label, pair_conf, _ = judge.aggregate(repeats_for_pair)
        first = repeats_for_pair[0]
        pair_choices.append(
            PairChoice(
                pair_id=pair_id,
                active_ref=first.active_ref,
                inactive_ref=first.inactive_ref,
                choice=pair_label,
                confidence=pair_conf,
                parsed=first.parsed,
                raw_response=first.raw_response,
                call=first.call,
                parsed_ok=any(c.parsed_ok for c in repeats_for_pair),
                error=first.error,
                active_side=first.active_side,
            )
        )
    fold_label, _, _ = judge.aggregate(
        [
            choices[(fold, pair_id, repeat)]
            for pair_id in range(n_pairs)
            for repeat in range(repeats)
        ]
    )
    return fold_label, pair_choices


def evaluate_task(
    dataset: str,
    records,
    judge: PairwiseReferenceJudge,
    *,
    context_records,
    n_test: int,
    repeats: int,
    max_workers: int,
    smoke: int | None,
    adjudicate: bool,
    randomize_sides: bool,
    panel: bool,
    panel_only: bool,
    panel_size: int,
    panel_repeats: int,
    potency_view: bool,
    potency_size: int,
    potency_only: bool,
    force_panel_decision: bool,
    local_only: bool,
    consensus: bool,
    stereo_view: bool,
    stereo_limit: int,
    no_pairs: bool,
    stereo_gated_pair: bool,
    halogen_gated_view: bool,
    halogen_deletion_view: bool,
    stereo_context_view: bool,
    nearest_view: bool,
    nearest_size: int,
    n_original: int,
    gate_extra_refs: bool,
    extra_ref_min_similarity: float,
) -> tuple[list[dict], list[dict]]:
    folds = (
        list(PILOT_FOLD_INDICES)
        if PILOT_FOLD_INDICES is not None
        else list(range(n_test))
    )
    if any(fold < 0 or fold >= n_test for fold in folds) or len(set(folds)) != len(folds):
        raise ValueError("Pilot fold indices are outside the task or contain duplicates.")
    if smoke is not None:
        folds = folds[:smoke]
    prepared = {}
    jobs = []

    def has_opposite_active_reference(fold: int, train_idx: list[int]) -> bool:
        query_key = Chem.MolToSmiles(
            records[fold].mol, isomericSmiles=False
        )
        query_isomer = Chem.MolToSmiles(
            records[fold].mol, isomericSmiles=True
        )
        return any(
            records[idx].label == "active"
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=False
            )
            == query_key
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=True
            )
            != query_isomer
            for idx in train_idx
        )

    def train_indices(fold: int) -> list[int]:
        indices = [i for i in range(len(records)) if i != fold]
        if (
            not gate_extra_refs
            or n_original >= len(records)
            or not indices
        ):
            return indices
        extra_indices = list(range(n_original, len(records)))
        max_similarity = max(
            tanimoto(records[fold].morgan, records[idx].morgan)
            for idx in extra_indices
        )
        if max_similarity >= extra_ref_min_similarity:
            return indices
        return [idx for idx in indices if idx < n_original]

    gated_folds = {
        fold
        for fold in folds
        if stereo_gated_pair
        and has_opposite_active_reference(
            fold,
            train_indices(fold),
        )
    }

    for fold in folds:
        train_idx = train_indices(fold)
        pairs = (
            []
            if no_pairs
            or (panel_only and not stereo_gated_pair)
            or (stereo_gated_pair and fold not in gated_folds)
            else judge.select_pairs(
                records,
                fold,
                train_idx,
                judge.n_pairs,
                strategy=judge.pair_strategy,
            )
        )
        prepared[fold] = {"pairs": pairs}
        if not no_pairs and (
            not panel_only or stereo_gated_pair
        ) and pairs:
            for pair_id, (a, i, score) in enumerate(pairs):
                active_side = (
                    "A"
                    if not randomize_sides or (fold + pair_id) % 2 == 0
                    else "B"
                )
                messages = judge.build_prompt(
                    dataset,
                    records,
                    fold,
                    a,
                    i,
                    score,
                    train_idx=train_idx,
                    active_side=active_side,
                )
                for repeat in range(repeats):
                    jobs.append(
                        (fold, pair_id, repeat, a, i, active_side, messages)
                    )

    choices: dict[tuple[int, int, int], PairChoice] = {}
    call_audit = []
    if jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge,
                    messages,
                    pair_id=pair_id,
                    active_ref=a,
                    inactive_ref=i,
                    tag=f"{dataset}:{fold}:pair{pair_id}:r{repeat}",
                    active_side=active_side,
                ): (fold, pair_id, repeat)
                for fold, pair_id, repeat, a, i, active_side, messages in jobs
            }
            for future in as_completed(future_map):
                fold, pair_id, repeat = future_map[future]
                choice = future.result()
                choices[(fold, pair_id, repeat)] = choice
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "pair",
                        "pair_id": pair_id,
                        "repeat": repeat,
                        "active_ref": choice.active_ref,
                        "inactive_ref": choice.inactive_ref,
                        "active_side": choice.active_side,
                        "choice": choice.choice,
                        "confidence": choice.confidence,
                        "parsed_ok": choice.parsed_ok,
                        "error": choice.error,
                        **choice.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} pair {pair_id} r{repeat}: "
                    f"{choice.choice} ({choice.confidence:.2f})"
                    + (f" ERROR={choice.error}" if choice.error else ""),
                    flush=True,
                )

    panel_results: dict[int, list[FinalChoice]] = {}
    panel_members: dict[int, tuple[list[int], list[int]]] = {}
    if panel or panel_only:
        panel_jobs = []
        for fold in folds:
            train_idx = train_indices(fold)
            active_panel, inactive_panel = judge.select_panel(
                records,
                fold,
                train_idx,
                n_per_class=panel_size,
            )
            panel_members[fold] = (active_panel, inactive_panel)
            if local_only:
                messages = judge.build_local_prompt(
                    dataset,
                    records,
                    fold,
                    train_idx,
                )
            else:
                messages = judge.build_panel_prompt(
                    dataset,
                    records,
                    fold,
                    train_idx,
                    active_panel,
                    inactive_panel,
                )
            for repeat in range(panel_repeats):
                panel_jobs.append((fold, repeat, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge_panel,
                    messages,
                    tag=f"{dataset}:{fold}:panel:r{repeat}",
                    force_decision=force_panel_decision,
                ): (fold, repeat)
                for fold, repeat, messages in panel_jobs
            }
            for future in as_completed(future_map):
                fold, repeat = future_map[future]
                result = future.result()
                panel_results.setdefault(fold, []).append(result)
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "panel",
                        "repeat": repeat,
                        "choice": result.label,
                        "confidence": result.confidence,
                        "parsed_ok": result.parsed_ok,
                        "error": result.error,
                        **result.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} panel r{repeat}: "
                    f"{result.label} ({result.confidence:.2f})"
                    + (f" ERROR={result.error}" if result.error else ""),
                    flush=True,
                )

    halogen_results: dict[int, list[FinalChoice]] = {}
    if halogen_gated_view:
        halogen_jobs = []
        for fold in folds:
            train_idx = train_indices(fold)
            active_panel, inactive_panel = judge.select_panel(
                records,
                fold,
                train_idx,
                n_per_class=panel_size,
            )
            messages = judge.build_halogen_cliff_prompt(
                dataset,
                records,
                fold,
                active_panel + inactive_panel,
                context_records=context_records,
            )
            if messages is not None:
                halogen_jobs.append((fold, messages))
        if halogen_jobs:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        judge.judge_panel,
                        messages,
                        tag=f"{dataset}:{fold}:halogen",
                    ): fold
                    for fold, messages in halogen_jobs
                }
                for future in as_completed(future_map):
                    fold = future_map[future]
                    result = future.result()
                    halogen_results.setdefault(fold, []).append(result)
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "halogen",
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} halogen: "
                        f"{result.label} ({result.confidence:.2f})"
                        + (f" ERROR={result.error}" if result.error else ""),
                        flush=True,
                    )

    halogen_deletion_results: dict[int, list[FinalChoice]] = {}
    if halogen_deletion_view:
        deletion_jobs = []
        for fold in folds:
            messages = judge.build_halogen_deletion_prompt(
                dataset,
                records,
                fold,
                train_indices(fold),
            )
            if messages is not None:
                deletion_jobs.append((fold, messages))
        if deletion_jobs:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        judge.judge_panel,
                        messages,
                        tag=f"{dataset}:{fold}:halogen_deletion",
                    ): fold
                    for fold, messages in deletion_jobs
                }
                for future in as_completed(future_map):
                    fold = future_map[future]
                    result = future.result()
                    halogen_deletion_results.setdefault(fold, []).append(result)
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "halogen_deletion",
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} halogen_deletion: "
                        f"{result.label} ({result.confidence:.2f})"
                        + (f" ERROR={result.error}" if result.error else ""),
                        flush=True,
                    )

    stereo_context_results: dict[int, list[FinalChoice]] = {}
    if stereo_context_view:
        stereo_context_jobs = []
        for fold in folds:
            messages = judge.build_stereo_context_prompt(
                dataset,
                records,
                fold,
                train_indices(fold),
            )
            if messages is not None:
                stereo_context_jobs.append((fold, messages))
        if stereo_context_jobs:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        judge.judge_panel,
                        messages,
                        tag=f"{dataset}:{fold}:stereo_context",
                    ): fold
                    for fold, messages in stereo_context_jobs
                }
                for future in as_completed(future_map):
                    fold = future_map[future]
                    result = future.result()
                    stereo_context_results.setdefault(fold, []).append(result)
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "stereo_context",
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} stereo_context: "
                        f"{result.label} ({result.confidence:.2f})"
                        + (f" ERROR={result.error}" if result.error else ""),
                        flush=True,
                    )

    stereo_gate_pair_results: dict[int, list[FinalChoice]] = {}
    if stereo_gated_pair and gated_folds:
        gate_jobs = []
        for fold in sorted(gated_folds):
            messages = judge.build_stereo_gate_pair_prompt(
                dataset,
                records,
                fold,
                train_indices(fold),
            )
            if messages is not None:
                gate_jobs.append((fold, messages))
        if gate_jobs:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        judge.judge_panel,
                        messages,
                        tag=f"{dataset}:{fold}:stereo_gate_pair",
                    ): fold
                    for fold, messages in gate_jobs
                }
                for future in as_completed(future_map):
                    fold = future_map[future]
                    result = future.result()
                    stereo_gate_pair_results.setdefault(fold, []).append(result)
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "stereo_gate_pair",
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} stereo_gate_pair: "
                        f"{result.label} ({result.confidence:.2f})"
                        + (f" ERROR={result.error}" if result.error else ""),
                        flush=True,
                    )

    stereo_results: dict[int, list[FinalChoice]] = {}
    if stereo_view:
        stereo_jobs = []
        for fold in folds:
            train_idx = train_indices(fold)
            stereo_pairs = judge.select_stereo_pairs(
                records,
                fold,
                train_idx,
                limit=stereo_limit,
            )
            messages = judge.build_stereo_prompt(
                dataset,
                records,
                fold,
                stereo_pairs,
            )
            stereo_jobs.append((fold, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge_panel,
                    messages,
                    tag=f"{dataset}:{fold}:stereo",
                ): fold
                for fold, messages in stereo_jobs
            }
            for future in as_completed(future_map):
                fold = future_map[future]
                result = future.result()
                stereo_results.setdefault(fold, []).append(result)
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "stereo",
                        "choice": result.label,
                        "confidence": result.confidence,
                        "parsed_ok": result.parsed_ok,
                        "error": result.error,
                        **result.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} stereo: "
                    f"{result.label} ({result.confidence:.2f})"
                    + (f" ERROR={result.error}" if result.error else ""),
                    flush=True,
                )

    potency_results: dict[int, list[FinalChoice]] = {}
    if potency_view:
        potency_jobs = []
        for fold in folds:
            train_idx = train_indices(fold)
            active_panel, inactive_panel = judge.select_panel(
                records,
                fold,
                train_idx,
                n_per_class=potency_size,
            )
            messages = judge.build_potency_prompt(
                dataset,
                records,
                fold,
                active_panel,
                inactive_panel,
            )
            potency_jobs.append((fold, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge_panel,
                    messages,
                    tag=f"{dataset}:{fold}:potency",
                ): fold
                for fold, messages in potency_jobs
            }
            for future in as_completed(future_map):
                fold = future_map[future]
                result = future.result()
                potency_results.setdefault(fold, []).append(result)
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "potency",
                        "choice": result.label,
                        "confidence": result.confidence,
                        "parsed_ok": result.parsed_ok,
                        "error": result.error,
                        **result.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} potency: "
                    f"{result.label} ({result.confidence:.2f})"
                    + (f" ERROR={result.error}" if result.error else ""),
                    flush=True,
                )

    nearest_results: dict[int, list[FinalChoice]] = {}
    if nearest_view:
        nearest_jobs = []
        for fold in folds:
            train_idx = train_indices(fold)
            active_panel, inactive_panel = judge.select_panel(
                records,
                fold,
                train_idx,
                n_per_class=nearest_size,
            )
            messages = judge.build_nearest_prompt(
                dataset,
                records,
                fold,
                active_panel,
                inactive_panel,
            )
            nearest_jobs.append((fold, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge_panel,
                    messages,
                    tag=f"{dataset}:{fold}:nearest",
                ): fold
                for fold, messages in nearest_jobs
            }
            for future in as_completed(future_map):
                fold = future_map[future]
                result = future.result()
                nearest_results.setdefault(fold, []).append(result)
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "nearest",
                        "choice": result.label,
                        "confidence": result.confidence,
                        "parsed_ok": result.parsed_ok,
                        "error": result.error,
                        **result.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} nearest: "
                    f"{result.label} ({result.confidence:.2f})"
                    + (f" ERROR={result.error}" if result.error else ""),
                    flush=True,
                )

    consensus_results = {}
    if consensus and not panel_only and jobs and panel_results:
        consensus_jobs = []
        for fold in folds:
            pair_label, pair_choices = aggregate_pair_choices(
                judge,
                choices,
                fold,
                len(prepared[fold]["pairs"]),
                repeats,
            )
            panel_result = aggregate_panel_results(panel_results.get(fold, []))
            if (
                panel_result is not None
                and panel_result.label in CLASSES
                and pair_label in CLASSES
                and panel_result.label != pair_label
            ):
                train_idx = train_indices(fold)
                messages = judge.build_consensus_prompt(
                    dataset,
                    records,
                    fold,
                    train_idx,
                    prepared[fold]["pairs"],
                    pair_choices,
                    panel_result,
                )
                consensus_jobs.append((fold, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.adjudicate,
                    messages,
                    tag=f"{dataset}:{fold}:consensus",
                ): fold
                for fold, messages in consensus_jobs
            }
            for future in as_completed(future_map):
                fold = future_map[future]
                final = future.result()
                consensus_results[fold] = final
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "consensus",
                        "choice": final.label,
                        "confidence": final.confidence,
                        "parsed_ok": final.parsed_ok,
                        "error": final.error,
                        **final.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} consensus: "
                    f"{final.label} ({final.confidence:.2f})"
                    + (f" ERROR={final.error}" if final.error else ""),
                    flush=True,
                )

    adjudications = {}
    if adjudicate and not panel_only and jobs:
        adjudication_jobs = []
        for fold in folds:
            pair_data = prepared[fold]["pairs"]
            pair_choices = []
            for pair_id in range(len(pair_data)):
                repeats_for_pair = [
                    choices[(fold, pair_id, repeat)]
                    for repeat in range(repeats)
                ]
                pair_label, pair_conf, _ = judge.aggregate(repeats_for_pair)
                first = repeats_for_pair[0]
                pair_choices.append(
                    PairChoice(
                        pair_id=pair_id,
                        active_ref=first.active_ref,
                        inactive_ref=first.inactive_ref,
                        choice=pair_label,
                        confidence=pair_conf,
                        parsed=first.parsed,
                        raw_response=first.raw_response,
                        call=first.call,
                        parsed_ok=any(c.parsed_ok for c in repeats_for_pair),
                        error=first.error,
                    )
                )
            fold_label, _, _ = judge.aggregate(
                [
                    choices[(fold, pair_id, repeat)]
                    for pair_id in range(len(pair_data))
                    for repeat in range(repeats)
                ]
            )
            if fold_label == "Inconclusive":
                train_idx = train_indices(fold)
                messages = judge.build_adjudication_prompt(
                    dataset,
                    records,
                    fold,
                    train_idx,
                    pair_data,
                    pair_choices,
                )
                adjudication_jobs.append((fold, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.adjudicate,
                    messages,
                    tag=f"{dataset}:{fold}:final",
                ): fold
                for fold, messages in adjudication_jobs
            }
            for future in as_completed(future_map):
                fold = future_map[future]
                final = future.result()
                adjudications[fold] = final
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "adjudication",
                        "choice": final.label,
                        "confidence": final.confidence,
                        "parsed_ok": final.parsed_ok,
                        "error": final.error,
                        **final.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} adjudication: "
                    f"{final.label} ({final.confidence:.2f})"
                    + (f" ERROR={final.error}" if final.error else ""),
                    flush=True,
                )

    rows = []
    for fold in folds:
        pair_data = prepared[fold]["pairs"]
        fold_choices = (
            []
            if no_pairs or not pair_data
            else [
                choices[(fold, pair_id, repeat)]
                for pair_id in range(len(pair_data))
                for repeat in range(repeats)
            ]
        )
        repeat_labels = []
        for repeat in range(repeats):
            if not panel_only and not no_pairs:
                repeat_choices = [
                    choices[(fold, pair_id, repeat)]
                    for pair_id in range(len(pair_data))
                ]
                repeat_labels.append(judge.aggregate(repeat_choices)[0])
        label, confidence, tally = judge.aggregate(fold_choices)
        final = adjudications.get(fold)
        if final is not None and final.parsed_ok:
            label = final.label
            confidence = final.confidence
        panel_repeats_for_fold = panel_results.get(fold, [])
        panel_result = aggregate_panel_results(panel_repeats_for_fold)
        active_panel, inactive_panel = panel_members.get(
            fold, ([], [])
        )
        controls = judge.panel_controls(
            records,
            fold,
            active_panel,
            inactive_panel,
        )
        if panel_only and panel_result is not None and panel_result.parsed_ok:
            label = panel_result.label
            confidence = panel_result.confidence
        halogen_result = aggregate_panel_results(
            halogen_results.get(fold, [])
        )
        if (
            halogen_gated_view
            and halogen_result is not None
            and halogen_result.parsed_ok
            and panel_result is not None
            and panel_result.parsed_ok
            and panel_result.label == "active"
            and halogen_result.label == "inactive"
        ):
            halogen_evidence = judge._one_fragment_cliff_evidence(
                records[fold],
                records,
                active_panel + inactive_panel,
            )
            halogen_count = sum(
                atom.GetSymbol() in {"F", "Cl", "Br", "I"}
                for atom in records[fold].mol.GetAtoms()
            )
            scaffold_support = sum(
                records[idx].scaffold == records[fold].scaffold
                for idx in active_panel
            )
            query_extra = "query_has_one_extra_fragment" in halogen_evidence
            reference_extra = (
                "reference_has_one_extra_fragment" in halogen_evidence
            )
            apply_halogen = (
                halogen_count == 1
                and (
                    query_extra
                    or (
                        reference_extra
                        and scaffold_support <= 1
                        and 0.80 < panel_result.confidence < 0.84
                    )
                )
            )
            if apply_halogen:
                label = halogen_result.label
                confidence = halogen_result.confidence
        deletion_result = aggregate_panel_results(
            halogen_deletion_results.get(fold, [])
        )
        if (
            halogen_deletion_view
            and deletion_result is not None
            and deletion_result.parsed_ok
            and deletion_result.label in CLASSES
            and deletion_result.confidence >= 0.6
        ):
            label = deletion_result.label
            confidence = deletion_result.confidence
        stereo_context_result = aggregate_panel_results(
            stereo_context_results.get(fold, [])
        )
        if (
            stereo_context_view
            and stereo_context_result is not None
            and stereo_context_result.parsed_ok
            and stereo_context_result.label in CLASSES
            and stereo_context_result.confidence >= 0.6
        ):
            label = stereo_context_result.label
            confidence = stereo_context_result.confidence
        if (
            stereo_gated_pair
            and fold in gated_folds
            and fold_choices
        ):
            gate_result = aggregate_panel_results(
                stereo_gate_pair_results.get(fold, [])
            )
            if (
                gate_result is not None
                and gate_result.parsed_ok
                and gate_result.label in CLASSES
                and gate_result.confidence >= 0.6
            ):
                label = gate_result.label
                confidence = gate_result.confidence
            else:
                gated_label, gated_confidence, _ = judge.aggregate(fold_choices)
                if gated_label in CLASSES:
                    label = gated_label
                    confidence = gated_confidence
        gate_result = aggregate_panel_results(
            stereo_gate_pair_results.get(fold, [])
        )
        consensus_final = consensus_results.get(fold)
        if consensus_final is not None and consensus_final.parsed_ok:
            label = consensus_final.label
            confidence = consensus_final.confidence
        stereo_result = aggregate_panel_results(stereo_results.get(fold, []))
        nearest_result = aggregate_panel_results(nearest_results.get(fold, []))
        potency_result = aggregate_panel_results(potency_results.get(fold, []))
        if (
            potency_only
            and potency_result is not None
            and potency_result.parsed_ok
        ):
            label = potency_result.label
            confidence = potency_result.confidence
        no_llm_choices = [
            judge.no_llm_choice(records, fold, a, i) for a, i, _ in pair_data
        ]
        pchembl_choices = [
            judge.no_llm_pchembl_choice(records, fold, a, i)
            for a, i, _ in pair_data
        ]
        pair_sides = [
            (
                "A"
                if not randomize_sides or (fold + pair_id) % 2 == 0
                else "B"
            )
            for pair_id in range(len(pair_data))
        ]

        def orient(choice: str, side: str) -> str:
            if side == "A":
                return choice
            return {"A": "B", "B": "A"}.get(choice, choice)

        no_llm_choices = [
            orient(choice, side)
            for choice, side in zip(no_llm_choices, pair_sides)
        ]
        pchembl_choices = [
            (orient(choice, side), estimate)
            for (choice, estimate), side in zip(pchembl_choices, pair_sides)
        ]
        no_llm_weights = {"active": 0.0, "inactive": 0.0}
        for choice in no_llm_choices:
            if choice == "A":
                no_llm_weights["active"] += 1.0
            elif choice == "B":
                no_llm_weights["inactive"] += 1.0
        if no_llm_weights["active"] == no_llm_weights["inactive"]:
            no_llm_label = "Inconclusive"
            no_llm_conf = 0.0
        else:
            no_llm_label = max(no_llm_weights, key=no_llm_weights.get)
            total = sum(no_llm_weights.values())
            no_llm_conf = abs(
                no_llm_weights["active"] - no_llm_weights["inactive"]
            ) / total
        pchembl_weights = {"active": 0.0, "inactive": 0.0}
        pchembl_estimates = []
        for choice, estimate in pchembl_choices:
            if choice == "A":
                pchembl_weights["active"] += 1.0
            elif choice == "B":
                pchembl_weights["inactive"] += 1.0
            if estimate is not None:
                pchembl_estimates.append(estimate)
        if pchembl_weights["active"] == pchembl_weights["inactive"]:
            pchembl_label = "Inconclusive"
            pchembl_conf = 0.0
        else:
            pchembl_label = max(pchembl_weights, key=pchembl_weights.get)
            total = sum(pchembl_weights.values())
            pchembl_conf = abs(
                pchembl_weights["active"] - pchembl_weights["inactive"]
            ) / total
        pchembl_estimate = (
            float(np.mean(pchembl_estimates)) if pchembl_estimates else None
        )
        flags = []
        if any(not c.parsed_ok for c in fold_choices):
            flags.append("pair_parse_failure")
        if any((c.call or {}).get("truncated") for c in fold_choices):
            flags.append("truncated_response")
        if final is not None and not final.parsed_ok:
            flags.append("adjudication_parse_failure")
        if final is not None and (final.call or {}).get("truncated"):
            flags.append("adjudication_truncated_response")
        if panel_result is not None and not panel_result.parsed_ok:
            flags.append("panel_parse_failure")
        if panel_result is not None and (panel_result.call or {}).get("truncated"):
            flags.append("panel_truncated_response")
        if consensus_final is not None and not consensus_final.parsed_ok:
            flags.append("consensus_parse_failure")
        if consensus_final is not None and (
            consensus_final.call or {}
        ).get("truncated"):
            flags.append("consensus_truncated_response")
        if stereo_result is not None and not stereo_result.parsed_ok:
            flags.append("stereo_parse_failure")
        if nearest_result is not None and not nearest_result.parsed_ok:
            flags.append("nearest_parse_failure")
        if potency_result is not None and not potency_result.parsed_ok:
            flags.append("potency_parse_failure")
        if potency_result is not None and (potency_result.call or {}).get(
            "truncated"
        ):
            flags.append("potency_truncated_response")
        if halogen_result is not None and not halogen_result.parsed_ok:
            flags.append("halogen_parse_failure")
        if halogen_result is not None and (
            halogen_result.call or {}
        ).get("truncated"):
            flags.append("halogen_truncated_response")
        if deletion_result is not None and not deletion_result.parsed_ok:
            flags.append("halogen_deletion_parse_failure")
        if deletion_result is not None and (
            deletion_result.call or {}
        ).get("truncated"):
            flags.append("halogen_deletion_truncated_response")
        if (
            stereo_context_result is not None
            and not stereo_context_result.parsed_ok
        ):
            flags.append("stereo_context_parse_failure")
        if stereo_context_result is not None and (
            stereo_context_result.call or {}
        ).get("truncated"):
            flags.append("stereo_context_truncated_response")
        if gate_result is not None and not gate_result.parsed_ok:
            flags.append("stereo_gate_pair_parse_failure")
        if gate_result is not None and (gate_result.call or {}).get(
            "truncated"
        ):
            flags.append("stereo_gate_pair_truncated_response")
        rows.append(
            {
                "dataset": dataset,
                "fold": fold,
                "sample_id": f"C{fold + 1:02d}",
                "true": records[fold].label,
                "llm_label": label,
                "llm_confidence": confidence,
                "no_llm_label": no_llm_label,
                "no_llm_confidence": no_llm_conf,
                "no_llm_pchembl_label": pchembl_label,
                "no_llm_pchembl_confidence": pchembl_conf,
                "no_llm_pchembl_estimate": pchembl_estimate,
                "pairs": [
                    {
                        "pair_id": pair_id,
                        "active_ref": a,
                        "inactive_ref": i,
                        "active_side": pair_sides[pair_id],
                        "selection_score": score,
                        "active_pchembl": records[a].pchembl,
                        "inactive_pchembl": records[i].pchembl,
                        "repeat_choices": [
                            (
                                choices[(fold, pair_id, repeat)].choice
                                if not panel_only and not no_pairs
                                else None
                            )
                            for repeat in range(repeats)
                        ],
                        "repeat_confidences": [
                            (
                                choices[(fold, pair_id, repeat)].confidence
                                if not panel_only and not no_pairs
                                else None
                            )
                            for repeat in range(repeats)
                        ],
                        "aggregate_label": (
                            judge.aggregate(
                                [
                                    choices[(fold, pair_id, repeat)]
                                    for repeat in range(repeats)
                                ]
                            )[0]
                            if not panel_only and not no_pairs
                            else None
                        ),
                        "no_llm_choice": no_llm_choices[pair_id],
                        "no_llm_pchembl_choice": pchembl_choices[pair_id][0],
                        "no_llm_pchembl_estimate": pchembl_choices[pair_id][1],
                    }
                    for pair_id, (a, i, score) in enumerate(pair_data)
                ],
                "choices": [choice_to_dict(c) for c in fold_choices],
                "repeat_labels": repeat_labels,
                "tally": tally,
                "flags": flags,
                "adjudication": final_to_dict(final) if final else None,
                "panel_label": (
                    panel_result.label if panel_result is not None else None
                ),
                "panel_confidence": (
                    panel_result.confidence
                    if panel_result is not None
                    else None
                ),
                "panel": (
                    final_to_dict(panel_result)
                    if panel_result is not None
                    else None
                ),
                "halogen_label": (
                    halogen_result.label
                    if halogen_result is not None
                    else None
                ),
                "halogen_confidence": (
                    halogen_result.confidence
                    if halogen_result is not None
                    else None
                ),
                "halogen": (
                    final_to_dict(halogen_result)
                    if halogen_result is not None
                    else None
                ),
                "halogen_deletion_label": (
                    deletion_result.label
                    if deletion_result is not None
                    else None
                ),
                "halogen_deletion_confidence": (
                    deletion_result.confidence
                    if deletion_result is not None
                    else None
                ),
                "halogen_deletion": (
                    final_to_dict(deletion_result)
                    if deletion_result is not None
                    else None
                ),
                "stereo_context_label": (
                    stereo_context_result.label
                    if stereo_context_result is not None
                    else None
                ),
                "stereo_context_confidence": (
                    stereo_context_result.confidence
                    if stereo_context_result is not None
                    else None
                ),
                "stereo_context": (
                    final_to_dict(stereo_context_result)
                    if stereo_context_result is not None
                    else None
                ),
                "stereo_gate_pair_label": (
                    gate_result.label if gate_result is not None else None
                ),
                "stereo_gate_pair_confidence": (
                    gate_result.confidence
                    if gate_result is not None
                    else None
                ),
                "stereo_gate_pair": (
                    final_to_dict(gate_result)
                    if gate_result is not None
                    else None
                ),
                "panel_repeats": [
                    final_to_dict(result)
                    for result in panel_repeats_for_fold
                ],
                "panel_members": {
                    "active": active_panel,
                    "inactive": inactive_panel,
                },
                "panel_controls": controls,
                "panel_no_llm_label": controls["similarity_vote_label"],
                "panel_no_llm_confidence": controls[
                    "similarity_vote_confidence"
                ],
                "panel_no_llm_pchembl_label": controls["pchembl_label"],
                "panel_no_llm_pchembl_confidence": controls[
                    "pchembl_confidence"
                ],
                "panel_no_llm_pchembl_estimate": controls[
                    "pchembl_estimate"
                ],
                "panel_nearest_label": controls["nearest_label"],
                "panel_nearest_confidence": controls["nearest_confidence"],
                "consensus": (
                    final_to_dict(consensus_final)
                    if consensus_final is not None
                    else None
                ),
                "stereo_label": (
                    stereo_result.label if stereo_result is not None else None
                ),
                "stereo_confidence": (
                    stereo_result.confidence
                    if stereo_result is not None
                    else None
                ),
                "stereo": (
                    final_to_dict(stereo_result)
                    if stereo_result is not None
                    else None
                ),
                "nearest_label": (
                    nearest_result.label if nearest_result is not None else None
                ),
                "nearest_confidence": (
                    nearest_result.confidence
                    if nearest_result is not None
                    else None
                ),
                "nearest": (
                    final_to_dict(nearest_result)
                    if nearest_result is not None
                    else None
                ),
                "potency_label": (
                    potency_result.label if potency_result is not None else None
                ),
                "potency_confidence": (
                    potency_result.confidence
                    if potency_result is not None
                    else None
                ),
                "potency": (
                    final_to_dict(potency_result)
                    if potency_result is not None
                    else None
                ),
            }
        )
    return rows, call_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--smoke", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--n-pairs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--pair-strategy",
        choices=("contrast", "legacy"),
        default="contrast",
    )
    parser.add_argument("--no-class-prior", action="store_true")
    parser.add_argument("--no-structural-diff", action="store_true")
    parser.add_argument("--local-evidence", action="store_true")
    parser.add_argument("--local-regression", action="store_true")
    parser.add_argument("--sidechain-evidence", action="store_true")
    parser.add_argument("--sidechain-min-fragments", type=int, default=4)
    parser.add_argument("--local-analog-evidence", action="store_true")
    parser.add_argument("--stereo-transfer", action="store_true")
    parser.add_argument("--one-fragment-cliff", action="store_true")
    parser.add_argument("--stereo-gated-pair", action="store_true")
    parser.add_argument("--halogen-gated-view", action="store_true")
    parser.add_argument("--halogen-deletion-view", action="store_true")
    parser.add_argument("--stereo-context-view", action="store_true")
    parser.add_argument("--no-functional-groups", action="store_true")
    parser.add_argument("--no-bond-signature", action="store_true")
    parser.add_argument("--functional-gate", action="store_true")
    parser.add_argument("--functional-max-support", type=int, default=1)
    parser.add_argument(
        "--auxiliary",
        dest="auxiliary",
        action="store_true",
        help="include non-target assay measurements in prompts",
    )
    parser.add_argument(
        "--no-auxiliary",
        dest="auxiliary",
        action="store_false",
        help="explicitly omit non-target assay measurements",
    )
    parser.set_defaults(auxiliary=False)
    parser.add_argument(
        "--topology",
        action="store_true",
        help="include the generic linker/attachment topology signature",
    )
    parser.add_argument("--key-pairs", action="store_true")
    parser.add_argument("--adjudicate", action="store_true")
    parser.add_argument("--no-randomize-sides", action="store_true")
    parser.add_argument("--panel", action="store_true")
    parser.add_argument("--panel-only", action="store_true")
    parser.add_argument("--panel-size", type=int, default=4)
    parser.add_argument("--panel-repeats", type=int, default=1)
    parser.add_argument("--potency-view", action="store_true")
    parser.add_argument("--potency-size", type=int, default=8)
    parser.add_argument("--potency-only", action="store_true")
    parser.add_argument("--force-panel-decision", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--consensus", action="store_true")
    parser.add_argument("--stereo-view", action="store_true")
    parser.add_argument("--stereo-limit", type=int, default=3)
    parser.add_argument("--no-pairs", action="store_true")
    parser.add_argument("--nearest-view", action="store_true")
    parser.add_argument("--nearest-size", type=int, default=6)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--extra-refs", action="store_true")
    parser.add_argument("--extra-context-refs", action="store_true")
    parser.add_argument("--gate-extra-refs", action="store_true")
    parser.add_argument("--extra-ref-min-similarity", type=float, default=0.7)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    started = time.time()
    manifest = json.loads(MANIFEST.read_text())
    measurements = json.loads(MEASUREMENTS.read_text())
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
    judge = PairwiseReferenceJudge(
        llm,
        n_pairs=args.n_pairs,
        max_tokens=ROUTE["max_tokens"],
        temperature=0.0,
        response_format=not args.no_response_format,
        pair_strategy=args.pair_strategy,
        include_class_prior=not args.no_class_prior,
        include_structural_differences=not args.no_structural_diff,
        include_local_evidence=args.local_evidence,
        include_local_regression=args.local_regression,
        include_sidechain_evidence=args.sidechain_evidence,
        sidechain_min_fragments=args.sidechain_min_fragments,
        include_local_analogs=args.local_analog_evidence,
        include_stereo_transfer=args.stereo_transfer,
        include_one_fragment_cliff=args.one_fragment_cliff,
        include_functional_groups=not args.no_functional_groups,
        include_bond_signature=not args.no_bond_signature,
        functional_gate=args.functional_gate,
        functional_max_support=args.functional_max_support,
        include_key_pairs=args.key_pairs,
        include_topology=args.topology,
        include_auxiliary=args.auxiliary,
    )
    preflight = llm.ping(timeout=30.0)
    if not preflight.get("ok"):
        raise RuntimeError(f"LLM preflight failed: {preflight}")
    print(f"preflight: {preflight}", flush=True)

    all_rows = []
    all_calls = []
    auxiliary_assays_used = {}
    for item in manifest:
        dataset = item["dataset"]
        if dataset not in wanted:
            continue
        frame = pd.read_csv(ROOT / item["path"])
        measured = measurements.get(dataset, {}).get("rows", [])
        auxiliary = load_auxiliary(dataset) if args.auxiliary else {}
        auxiliary_assays_used[dataset] = AUX_ASSAYS.get(dataset, {})
        pchembl_map = {
            row["canonical_smiles"]: row["pchembl_value"]
            for row in measured
            if row.get("pchembl_value") is not None
        }
        records = ReferenceLLMClassifier.records_from_frame(
            frame,
            pchembl_by_canonical=pchembl_map,
            auxiliary_by_canonical=auxiliary,
        )
        extra_path = EXTRA / f"{dataset}_extra.csv"
        extra_records = []
        if (
            (args.extra_refs or args.extra_context_refs)
            and extra_path.exists()
        ):
            extra_frame = pd.read_csv(extra_path)
            extra_measured = {
                row["canonical_smiles"]: row["pchembl_value"]
                for row in measured
                if row.get("pchembl_value") is not None
            }
            if "pchembl_value" in extra_frame.columns:
                extra_measured.update(
                    {
                        row["canonical_smiles"]: row["pchembl_value"]
                        for _, row in extra_frame.iterrows()
                        if pd.notna(row.get("pchembl_value"))
                    }
                )
            extra_records = ReferenceLLMClassifier.records_from_frame(
                extra_frame,
                smiles_col="canonical_smiles",
                label_col="class_label",
                pchembl_by_canonical=extra_measured,
                auxiliary_by_canonical=auxiliary,
            )
        if args.extra_refs:
            records = records + extra_records
        context_records = (
            records + extra_records
            if args.extra_context_refs and not args.extra_refs
            else records
        )
        rows, calls = evaluate_task(
            dataset,
            records,
            judge,
            context_records=context_records,
            n_test=item["n"],
            repeats=args.repeats,
            max_workers=args.max_workers,
            smoke=args.smoke,
            adjudicate=args.adjudicate,
            randomize_sides=not args.no_randomize_sides,
            panel=args.panel,
            panel_only=args.panel_only,
            panel_size=args.panel_size,
            panel_repeats=args.panel_repeats,
            potency_view=args.potency_view,
            potency_size=args.potency_size,
            potency_only=args.potency_only,
            force_panel_decision=args.force_panel_decision,
            local_only=args.local_only,
            consensus=args.consensus,
            stereo_view=args.stereo_view,
            stereo_limit=args.stereo_limit,
            no_pairs=args.no_pairs,
            stereo_gated_pair=args.stereo_gated_pair,
            halogen_gated_view=args.halogen_gated_view,
            halogen_deletion_view=args.halogen_deletion_view,
            stereo_context_view=args.stereo_context_view,
            nearest_view=args.nearest_view,
            nearest_size=args.nearest_size,
            n_original=item["n"],
            gate_extra_refs=args.gate_extra_refs,
            extra_ref_min_similarity=args.extra_ref_min_similarity,
        )
        all_rows.extend(rows)
        all_calls.extend(calls)
        write_json(args.output / f"{dataset}.json", rows)

    predictions = pd.DataFrame(
        [
            {
                "dataset": row["dataset"],
                "fold": row["fold"],
                "sample_id": row["sample_id"],
                "true": row["true"],
                "llm_label": row["llm_label"],
                "llm_confidence": row["llm_confidence"],
                "no_llm_label": row["no_llm_label"],
                "no_llm_confidence": row["no_llm_confidence"],
                "no_llm_pchembl_label": row["no_llm_pchembl_label"],
                "no_llm_pchembl_confidence": row["no_llm_pchembl_confidence"],
                "panel_label": row.get("panel_label"),
                "panel_confidence": row.get("panel_confidence"),
                "panel_no_llm_label": row.get("panel_no_llm_label"),
                "panel_no_llm_confidence": row.get(
                    "panel_no_llm_confidence"
                ),
                "panel_no_llm_pchembl_label": row.get(
                    "panel_no_llm_pchembl_label"
                ),
                "panel_no_llm_pchembl_confidence": row.get(
                    "panel_no_llm_pchembl_confidence"
                ),
                "panel_no_llm_pchembl_estimate": row.get(
                    "panel_no_llm_pchembl_estimate"
                ),
                "panel_nearest_label": row.get("panel_nearest_label"),
                "panel_nearest_confidence": row.get(
                    "panel_nearest_confidence"
                ),
                "stereo_label": row.get("stereo_label"),
                "stereo_confidence": row.get("stereo_confidence"),
                "nearest_label": row.get("nearest_label"),
                "nearest_confidence": row.get("nearest_confidence"),
                "potency_label": row.get("potency_label"),
                "potency_confidence": row.get("potency_confidence"),
                "halogen_deletion_label": row.get(
                    "halogen_deletion_label"
                ),
                "halogen_deletion_confidence": row.get(
                    "halogen_deletion_confidence"
                ),
                "stereo_context_label": row.get("stereo_context_label"),
                "stereo_context_confidence": row.get(
                    "stereo_context_confidence"
                ),
                "stereo_gate_pair_label": row.get(
                    "stereo_gate_pair_label"
                ),
                "stereo_gate_pair_confidence": row.get(
                    "stereo_gate_pair_confidence"
                ),
                "pair_choices": json.dumps(
                    [
                        p.get("aggregate_label", p.get("llm_choice"))
                        for p in row["pairs"]
                    ]
                ),
                "flags": json.dumps(row["flags"]),
            }
            for row in all_rows
        ]
    )
    predictions.to_csv(args.output / "predictions.csv", index=False)
    metric_rows = []
    for dataset, frame in predictions.groupby("dataset", sort=True):
        for method, col in (
            ("pairwise_llm", "llm_label"),
            ("pairwise_no_llm", "no_llm_label"),
            ("pairwise_no_llm_pchembl", "no_llm_pchembl_label"),
            ("panel_llm", "panel_label"),
            ("panel_no_llm", "panel_no_llm_label"),
            ("panel_no_llm_pchembl", "panel_no_llm_pchembl_label"),
            ("panel_nearest", "panel_nearest_label"),
            ("stereo_llm", "stereo_label"),
            ("nearest_llm", "nearest_label"),
            ("potency_llm", "potency_label"),
        ):
            if col not in frame or frame[col].isna().all():
                continue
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
            "status": "complete",
            "route": {**ROUTE, "api_key": "<configured>"},
            "preflight": preflight,
            "settings": {
                "n_pairs": args.n_pairs,
                "repeats": args.repeats,
                "temperature": 0.0,
                "max_tokens": ROUTE["max_tokens"],
                "response_format": not args.no_response_format,
                "max_workers": args.max_workers,
                "extra_refs": args.extra_refs,
                "extra_context_refs": args.extra_context_refs,
                "gate_extra_refs": args.gate_extra_refs,
                "extra_ref_min_similarity": args.extra_ref_min_similarity,
                "pair_strategy": args.pair_strategy,
                "class_prior": not args.no_class_prior,
                "structural_differences": not args.no_structural_diff,
                "local_evidence": args.local_evidence,
                "local_regression": args.local_regression,
                "sidechain_evidence": args.sidechain_evidence,
                "sidechain_min_fragments": args.sidechain_min_fragments,
                "local_analog_evidence": args.local_analog_evidence,
                "stereo_transfer": args.stereo_transfer,
                "one_fragment_cliff": args.one_fragment_cliff,
                "stereo_gated_pair": args.stereo_gated_pair,
                "halogen_gated_view": args.halogen_gated_view,
                "halogen_deletion_view": args.halogen_deletion_view,
                "stereo_context_view": args.stereo_context_view,
                "functional_groups": not args.no_functional_groups,
                "bond_signature": not args.no_bond_signature,
                "functional_gate": args.functional_gate,
                "functional_max_support": args.functional_max_support,
                "auxiliary": args.auxiliary,
                "topology": args.topology,
                "key_pairs": args.key_pairs,
                "adjudicate": args.adjudicate,
                "randomize_sides": not args.no_randomize_sides,
                "panel": args.panel or args.panel_only,
                "panel_only": args.panel_only,
                "panel_size": args.panel_size,
                "panel_repeats": args.panel_repeats,
                "potency_view": args.potency_view,
                "potency_size": args.potency_size,
                "potency_only": args.potency_only,
                "force_panel_decision": args.force_panel_decision,
                "local_only": args.local_only,
                "consensus": args.consensus,
                "stereo_view": args.stereo_view,
                "stereo_limit": args.stereo_limit,
                "no_pairs": args.no_pairs,
                "nearest_view": args.nearest_view,
                "nearest_size": args.nearest_size,
                "auxiliary_assays": auxiliary_assays_used,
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
