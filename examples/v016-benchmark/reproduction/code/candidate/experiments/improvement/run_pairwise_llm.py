"""Run pairwise LLM reference judging and its no-LLM control."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import sklearn
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from molactagent.llm import LLMClient
from auxiliary_measurements import AUX_ASSAYS, load_auxiliary
from assay_reference_policy import eligible_same_assay_references
from pairwise_llm import (
    FinalChoice,
    PairChoice,
    PointwiseStructureCard,
    PairwiseReferenceJudge,
    _pair_retrieval_similarity,
    activity_weighted_tanimoto,
    fit_activity_bit_weights,
)
from reference_llm import (
    CLASSES,
    LABEL_CUTOFFS,
    TASK_CONTEXT,
    ReferenceLLMClassifier,
    tanimoto,
)
from run_reference_llm import ROUTE, metrics, write_json
from verified_measurements import verify_sidecar

RUN = ROOT / "results/improvement/20261119/pairwise_llm"
MANIFEST = ROOT / "results/improvement/20261015/input_manifest.json"
MEASUREMENTS = ROOT / "data/improvement/paper8/measurements.json"
DEVELOPMENT_MANIFEST = ROOT / "experiments/improvement/development_catalogue_manifest_20261015.json"
EXTRA = ROOT / "data/improvement/extra_refs"
DOCUMENTS = ROOT / "data/improvement/chembl_documents"


def outer_train_indices(
    molecule_groups: list[str],
    fold: int,
) -> list[int]:
    query_group = molecule_groups[fold]
    return [
        index
        for index, group in enumerate(molecule_groups)
        if group != query_group
    ]


def build_crossfit_error_casebook(
    dataset: str,
    records,
    molecule_groups: list[str],
    query_idx: int,
    outer_train_idx: list[int],
    judge: PairwiseReferenceJudge,
    *,
    n_pairs: int,
    repeats: int,
    max_workers: int,
    cases_per_class: int = 2,
    randomize_sides: bool = True,
) -> tuple[list[dict], list[dict], str | None]:
    """Generate same-assay, inner-OOF examples without outer-query leakage."""
    if query_idx in outer_train_idx:
        raise ValueError("Outer test molecule must not appear in its training fold.")

    query = records[query_idx]
    selected_indices = []
    similarities = {}
    for label in CLASSES:
        candidates = [
            idx for idx in outer_train_idx if records[idx].label == label
        ]
        candidates.sort(
            key=lambda idx: (
                -_pair_retrieval_similarity(
                    query, records[idx], judge.pair_similarity_mode
                ),
                idx,
            )
        )
        selected_indices.extend(candidates[:cases_per_class])
    selected_indices = sorted(
        set(selected_indices),
        key=lambda idx: (
            -_pair_retrieval_similarity(
                query, records[idx], judge.pair_similarity_mode
            ),
            idx,
        ),
    )
    for idx in selected_indices:
        similarities[idx] = _pair_retrieval_similarity(
            query, records[idx], judge.pair_similarity_mode
        )

    case_data = {}
    jobs = []
    for case_idx in selected_indices:
        inner_train_idx = [
            idx
            for idx in outer_train_idx
            if molecule_groups[idx] != molecule_groups[case_idx]
        ]
        if query_idx in inner_train_idx or case_idx in inner_train_idx:
            raise AssertionError("Nested fold leaked its query or calibration case.")
        pairs = judge.select_pairs(
            records,
            case_idx,
            inner_train_idx,
            n_pairs,
            strategy=judge.pair_strategy,
            similarity_mode=judge.pair_similarity_mode,
        )
        case_data[case_idx] = {
            "inner_train_count": len(inner_train_idx),
            "pairs": pairs,
            "choices": {},
        }
        for pair_id, (active_ref, inactive_ref, score) in enumerate(pairs):
            active_side = (
                "A"
                if not randomize_sides
                or (query_idx + case_idx + pair_id) % 2 == 0
                else "B"
            )
            messages = judge.build_prompt(
                dataset,
                records,
                case_idx,
                active_ref,
                inactive_ref,
                score,
                train_idx=inner_train_idx,
                active_side=active_side,
                excluded_reference_indices={
                    ref_idx for pair in pairs for ref_idx in pair[:2]
                },
                pair_similarity_mode=judge.pair_similarity_mode,
            )
            for repeat in range(repeats):
                jobs.append(
                    (
                        case_idx,
                        pair_id,
                        repeat,
                        active_ref,
                        inactive_ref,
                        active_side,
                        messages,
                    )
                )

    call_audit = []
    if jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge,
                    messages,
                    pair_id=pair_id,
                    active_ref=active_ref,
                    inactive_ref=inactive_ref,
                    tag=(
                        f"{dataset}:outer{query_idx}:case{case_idx}:"
                        f"pair{pair_id}:r{repeat}:crossfit"
                    ),
                    active_side=active_side,
                ): (
                    case_idx,
                    pair_id,
                    repeat,
                    active_ref,
                    inactive_ref,
                    active_side,
                )
                for (
                    case_idx,
                    pair_id,
                    repeat,
                    active_ref,
                    inactive_ref,
                    active_side,
                    messages,
                ) in jobs
            }
            for future in as_completed(future_map):
                (
                    case_idx,
                    pair_id,
                    repeat,
                    active_ref,
                    inactive_ref,
                    active_side,
                ) = future_map[future]
                result = future.result()
                case_data[case_idx]["choices"][(pair_id, repeat)] = result
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": query_idx,
                        "stage": "crossfit_casebook_pair",
                        "inner_sample_id": f"C{case_idx + 1:02d}",
                        "inner_sample_index": case_idx,
                        "pair_id": pair_id,
                        "repeat": repeat,
                        "active_ref": active_ref,
                        "inactive_ref": inactive_ref,
                        "active_side": active_side,
                        "choice": result.choice,
                        "confidence": result.confidence,
                        "parsed_ok": result.parsed_ok,
                        "error": result.error,
                        **result.call,
                    }
                )

    casebook = []
    for case_idx in selected_indices:
        data = case_data[case_idx]
        choices = [
            data["choices"][(pair_id, repeat)]
            for pair_id in range(len(data["pairs"]))
            for repeat in range(repeats)
            if (pair_id, repeat) in data["choices"]
        ]
        valid_choices = [
            choice
            for choice in choices
            if choice.parsed_ok
            and choice.choice in {"A", "B"}
            and not bool((choice.call or {}).get("truncated"))
        ]
        prediction, confidence, tally = judge.aggregate(valid_choices)
        case = {
            "sample_id": f"C{case_idx + 1:02d}",
            "sample_index": case_idx,
            "smiles": Chem.MolToSmiles(
                records[case_idx].mol, isomericSmiles=True
            ),
            "observed_label": records[case_idx].label,
            "measured_pchembl": records[case_idx].pchembl,
            "similarity_to_outer_test": similarities[case_idx],
            "inner_prediction": prediction,
            "inner_confidence": confidence,
            "inner_valid_pair_calls": len(valid_choices),
            "inner_pair_count": len(data["pairs"]),
            "inner_train_count": data["inner_train_count"],
            "eligible_for_prompt": (
                prediction in CLASSES and len(valid_choices) >= 2
            ),
            "inner_pair_choices": [
                choice_to_dict(choice) for choice in choices
            ],
            "inner_aggregate": tally,
        }
        casebook.append(case)

    nearest = max(
        casebook,
        key=lambda case: (
            case["similarity_to_outer_test"],
            -case["sample_index"],
        ),
        default=None,
    )
    return (
        casebook,
        call_audit,
        nearest["observed_label"] if nearest is not None else None,
    )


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


def _append_pose_ensemble_evidence(
    messages: list[dict],
    evidence: dict,
    query_idx: int,
    active_ref: int,
    inactive_ref: int,
    active_side: str,
) -> None:
    """Append label-blind target-structure evidence to a pairwise judgment."""
    from pparg_pose_mode_evidence import format_compound_evidence

    query_id = f"C{query_idx + 1:02d}"
    if active_side == "A":
        ref_a_idx, ref_b_idx = active_ref, inactive_ref
    else:
        ref_a_idx, ref_b_idx = inactive_ref, active_ref
    ids = {
        "TEST COMPOUND": query_id,
        "REFERENCE A": f"C{ref_a_idx + 1:02d}",
        "REFERENCE B": f"C{ref_b_idx + 1:02d}",
    }
    missing = [sample_id for sample_id in ids.values()
               if sample_id not in evidence.get("molecules", {})]
    if missing:
        raise ValueError(
            "Pose-ensemble evidence does not cover the pairwise fold: "
            + ", ".join(missing)
        )
    block = [
        "PROTEIN-POSE ENSEMBLE (supporting structural hypotheses)",
        "These poses were generated without assay labels. Vina values are docking "
        "scores, not measured IC50 or binding affinity. Close N/O/S distances do "
        "not prove hydrogen bonds. 5Y2O and 5YCP are separate receptor structures; "
        "disagreement between them is uncertainty, not a vote. Use these details "
        "alongside same-assay SAR, and never classify from a docking score alone.",
    ]
    for role, sample_id in ids.items():
        block.append(format_compound_evidence(sample_id, evidence))
    messages[1]["content"] += "\n\n" + "\n".join(block)


def validate_boundary_support_evidence(
    dataset: str,
    records,
    n_test: int,
    evidence: dict,
) -> dict[int, dict]:
    """Validate fold-local support references against the exact assay inputs."""
    if (
        dataset != "CHEMBL1136170"
        or evidence.get("dataset") != dataset
        or evidence.get("assay") != "CHEMBL759452"
        or evidence.get("external_reference_count") != 0
        or evidence.get("test_labels_or_svm_outputs_included") is not False
    ):
        raise ValueError("Boundary-support evidence provenance does not match the frozen assay.")
    if n_test != 17 or len(records) != 17:
        raise ValueError("Boundary-support evidence requires the 17 original assay molecules only.")

    rows_by_fold = {}
    forbidden_fields = {
        "true", "true_label", "true_label_audit_only", "svm_prediction",
        "same_assay_svm_prediction", "decision_margin",
        "same_assay_svm_decision_margin_offline_only",
        "signed_influence", "signed_influence_offline_only",
    }
    for row in evidence.get("rows", []):
        fold = int(row["fold"])
        if fold < 0 or fold >= n_test or fold in rows_by_fold:
            raise ValueError(f"Invalid or duplicate boundary-support fold: {fold}")
        if row.get("query_sample_id") != f"C{fold + 1:02d}":
            raise ValueError(f"Boundary-support query ID does not match fold {fold}.")
        if forbidden_fields.intersection(row):
            raise ValueError(f"Boundary-support prompt row contains a forbidden model/test field: fold {fold}")
        refs = row.get("references") or []
        if len(refs) != 2 or {ref.get("label") for ref in refs} != {"active", "inactive"}:
            raise ValueError(f"Fold {fold} must have exactly one active and one inactive reference.")
        seen_indices = set()
        for ref in refs:
            sample_id = str(ref.get("sample_id", ""))
            if len(sample_id) != 3 or not sample_id.startswith("C") or not sample_id[1:].isdigit():
                raise ValueError(f"Invalid boundary reference ID in fold {fold}: {sample_id}")
            ref_idx = int(sample_id[1:]) - 1
            if ref_idx == fold or ref_idx in seen_indices or not 0 <= ref_idx < n_test:
                raise ValueError(f"Boundary reference is not a distinct training molecule in fold {fold}.")
            seen_indices.add(ref_idx)
            record = records[ref_idx]
            if record.canonical != ref.get("canonical_smiles") or record.label != ref.get("label"):
                raise ValueError(f"Boundary reference structure/class mismatch for {sample_id}.")
            measured = ref.get("same_assay_pchembl")
            if record.pchembl is None or measured is None or not math.isclose(
                float(record.pchembl), float(measured), rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(f"Boundary reference potency mismatch for {sample_id}.")
            similarity = float(ref.get("morgan_tanimoto_to_query"))
            expected_similarity = float(tanimoto(records[fold].morgan, record.morgan))
            if not 0.0 <= similarity <= 1.0 or not math.isclose(
                similarity, expected_similarity, rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(f"Boundary reference similarity mismatch for {sample_id}.")
        rows_by_fold[fold] = row
    if set(rows_by_fold) != set(range(n_test)):
        raise ValueError("Boundary-support evidence must cover all 17 assay folds.")
    return rows_by_fold


def _append_boundary_support_evidence(
    messages: list[dict],
    row: dict,
    records,
    query_idx: int,
    train_idx: list[int],
) -> None:
    """Add same-assay SVM support examples without exposing its test decision."""
    if row.get("fold") != query_idx:
        raise ValueError("Boundary-support evidence row/fold mismatch.")
    training = set(train_idx)
    blocks = [
        "SAME-ASSAY DECISION-BOUNDARY REFERENCES (outer-training observations)",
        "A fold-local SVM was used only to nominate one influential training "
        "support molecule from each measured class. Its test prediction, margin, "
        "signed contributions, and class vote are withheld. These observations "
        "are evidence to inspect, not a prediction or voting rule. If a molecule "
        "also appears as reference A or B above, it is the same observation and "
        "must not be counted twice.",
    ]
    for ref in row["references"]:
        sample_id = ref["sample_id"]
        ref_idx = int(sample_id[1:]) - 1
        if ref_idx not in training or ref_idx == query_idx:
            raise ValueError(f"Boundary reference {sample_id} is outside outer training fold {query_idx}.")
        record = records[ref_idx]
        if record.label != ref["label"] or record.canonical != ref["canonical_smiles"]:
            raise ValueError(f"Boundary reference changed after provenance validation: {sample_id}.")
        pchembl_text = (
            f"{float(record.pchembl):.3f}"
            if record.pchembl is not None
            else "NA"
        )
        blocks.extend([
            f"{sample_id}: measured_class={record.label}; "
            f"same_assay_pChEMBL={pchembl_text}; "
            f"Morgan_Tanimoto_to_test={float(ref['morgan_tanimoto_to_query']):.4f}",
            f"SMILES={record.canonical}",
        ])
    block = "\n".join(blocks)
    if len(messages) < 2 or messages[1].get("role") != "user":
        raise ValueError("Unexpected pairwise prompt structure for boundary evidence.")
    marker = "\nQUESTION\n"
    content = messages[1].get("content", "")
    if content.count(marker) != 1:
        raise ValueError("Could not locate the pairwise question for boundary evidence.")
    messages[1]["content"] = content.replace(marker, f"\n{block}\n{marker}", 1)


def final_to_dict(choice) -> dict:
    return {
        "label": choice.label,
        "confidence": choice.confidence,
        "parsed_ok": choice.parsed_ok,
        "error": choice.error,
        "parsed": choice.parsed,
        "raw_response": choice.raw_response,
        "call": choice.call,
        "attempts": choice.attempts,
    }


def _pair_side_class(choice: str, active_side: str) -> str | None:
    """Translate a randomized A/B choice back to its measured class."""
    if choice not in {"A", "B"}:
        return None
    return "active" if choice == active_side else "inactive"


def aggregate_panel_results(
    results: list[FinalChoice],
    *,
    strict_uncertainty_majority: bool = False,
) -> FinalChoice | None:
    if not results:
        return None
    if strict_uncertainty_majority:
        labels = (*CLASSES, "Uncertain")
        valid = [
            result
            for result in results
            if result.parsed_ok and result.label in labels
        ]
        counts = {label: 0 for label in labels}
        for result in valid:
            counts[result.label] += 1
        required_votes = len(results) // 2 + 1
        leaders = [
            label for label in labels if counts[label] == max(counts.values())
        ]
        winner = leaders[0] if len(leaders) == 1 else None
        accepted = (
            winner in CLASSES
            and counts[winner] >= required_votes
        )
        label = winner if accepted else "Inconclusive"
        agreeing = [result for result in valid if result.label == winner]
        representative = agreeing[0] if agreeing else (valid[0] if valid else results[0])
        confidence = (
            float(np.mean([result.confidence for result in agreeing]))
            if accepted and agreeing
            else 0.0
        )
        return FinalChoice(
            label=label,
            confidence=confidence,
            parsed={
                "choice": label if accepted else "Uncertain",
                "aggregation": "strict_majority_including_uncertain_votes",
                "vote_counts": counts,
                "required_votes": required_votes,
                "valid_votes": len(valid),
                "selected_label": winner if accepted else None,
            },
            raw_response=representative.raw_response,
            call={"aggregation": "strict_majority_including_uncertain_votes"},
            parsed_ok=bool(valid),
            error=(
                None
                if valid
                else "No panel response passed validation."
            ),
        )

    weights = {label: 0.0 for label in CLASSES}
    parsed_labels = []
    parsed_confidences = []
    for result in results:
        if result.parsed_ok and result.label in weights:
            weights[result.label] += result.confidence
            parsed_labels.append(result.label)
            parsed_confidences.append(result.confidence)
    if not parsed_labels:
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
        elif weights["active"] != weights["inactive"]:
            label = max(weights, key=weights.get)
            confidence = weights[label] / sum(weights.values())
        else:
            label = "Inconclusive"
            confidence = 0.0
        if len(set(parsed_labels)) == 1 and parsed_confidences:
            confidence = float(np.mean(parsed_confidences))
    usable = [result for result in results if result.parsed_ok]
    first = next(
        (result for result in usable if result.label == label),
        usable[0] if usable else results[0],
    )
    return FinalChoice(
        label=label,
        confidence=confidence,
        parsed=first.parsed,
        raw_response=first.raw_response,
        call=first.call,
        parsed_ok=bool(usable),
        error=None if usable else "No panel response passed validation.",
    )


def aggregate_blind_conflict_reviews(
    results: list[FinalChoice],
    *,
    requested_repeats: int,
) -> tuple[FinalChoice | None, dict]:
    """Accept a blind review class only with a strict majority of LLM votes."""
    labels = (*CLASSES, "Uncertain")
    counts = {label: 0 for label in labels}
    valid = [
        result
        for result in results
        if result.parsed_ok and result.label in counts
    ]
    for result in valid:
        counts[result.label] += 1

    required_votes = requested_repeats // 2 + 1
    leaders = [label for label in labels if counts[label] == max(counts.values())]
    winner = leaders[0] if len(leaders) == 1 else None
    has_majority = winner is not None and counts[winner] >= required_votes
    audit = {
        "requested_repeats": requested_repeats,
        "valid_repeats": len(valid),
        "required_votes": required_votes,
        "vote_counts": counts,
        "decision": (
            "apply_llm_majority"
            if has_majority
            else "retain_initial_panel_no_valid_review"
            if not valid
            else "retain_initial_panel_no_majority"
        ),
        "selected_label": winner if has_majority else None,
    }
    if not has_majority:
        return None, audit

    agreeing = [result for result in valid if result.label == winner]
    representative = agreeing[0]
    return FinalChoice(
        label=winner,
        confidence=float(np.mean([result.confidence for result in agreeing])),
        parsed={
            "choice": winner,
            "aggregation": "strict_majority_of_blind_llm_reviews",
            "vote_counts": counts,
            "required_votes": required_votes,
        },
        raw_response=representative.raw_response,
        call={"aggregation": "strict_majority_of_blind_llm_reviews"},
        parsed_ok=True,
    ), audit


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


def run_panel_judgment(
    judge: PairwiseReferenceJudge,
    messages: list[dict],
    *,
    tag: str,
    force_decision: bool,
    checkpoint: Path,
    resume: bool,
    source_fingerprint: str,
    check_only: bool = False,
) -> FinalChoice | None:
    identity = {
        "messages": messages,
        "tag": tag,
        "force_decision": force_decision,
        "temperature": judge.temperature,
        "max_tokens": judge.max_tokens,
        "response_format": judge.use_response_format,
        "model": judge.llm.model_name,
        "base_url": str(judge.llm.client.base_url),
        "source_fingerprint": source_fingerprint,
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if checkpoint.exists():
        if not resume:
            raise ValueError(f"Panel checkpoint exists at {checkpoint}; use --resume.")
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("fingerprint") != fingerprint:
            raise ValueError(f"Panel checkpoint inputs or implementation changed: {checkpoint}")
        return FinalChoice(**saved["result"])
    if check_only:
        return None
    result = judge.judge_panel(messages, tag=tag, force_decision=force_decision)
    write_json(
        checkpoint,
        {"fingerprint": fingerprint, "result": final_to_dict(result)},
    )
    return result


def build_conflict_review_messages(
    messages: list[dict],
    panel_repeats: list[FinalChoice],
    panel_result: FinalChoice,
    controls: dict,
    *,
    blinded: bool = False,
) -> list[dict]:
    """Ask the LLM to resolve a panel/retrieval disagreement from the same evidence."""
    review_messages = [dict(message) for message in messages]
    if blinded:
        review = """
INDEPENDENT SECOND-STAGE LLM REVIEW (BLINDED)
The first-stage classification, its confidence and repeat-vote counts, and the
aggregate similarity-neighbor direction are withheld. The prompt also omits
the aggregate active/inactive similarity share and the class of the nearest
retrieved neighbor. Make a fresh classification using only the assay context,
molecular structures, physicochemical comparisons, and measured reference
labels already shown above. Do not infer or reproduce any hidden output.
Return choice, confidence, decisive_evidence, counter_evidence, and rationale
as JSON. You may return Uncertain only when the available chemical evidence
does not support either measured class; the active/inactive label must remain
your judgment from the displayed experimental comparisons.
""".strip()
    else:
        labels = (*CLASSES, "Uncertain")
        vote_counts = {
            label: sum(
                result.parsed_ok and result.label == label
                for result in panel_repeats
            )
            for label in labels
        }
        review = f"""
SECOND-STAGE LLM REVIEW
Your first-stage panel result was {panel_result.label} with confidence
{panel_result.confidence:.2f}. Across {len(panel_repeats)} panel judgments, the
parsed vote counts were active={vote_counts['active']},
inactive={vote_counts['inactive']}, uncertain={vote_counts['Uncertain']}.
A label-only similarity-weighted neighbor control suggests
{controls['similarity_vote_label']} (vote-margin confidence
{controls['similarity_vote_confidence']:.2f}); the closest retrieved label is
{controls['nearest_label']} (confidence
{controls['nearest_confidence']:.2f}). These controls can be wrong and are not
ground truth or decision rules. Reassess the structural comparisons and
measured labels above. You are the final classifier: retain or change the
first-stage result only when the displayed chemical evidence supports it.
Return choice, confidence, decisive_evidence, counter_evidence, and rationale
as JSON. You may return Uncertain if the evidence does not justify either
class; do not copy either signal automatically.
""".strip()
    if not review_messages or review_messages[-1].get("role") != "user":
        raise ValueError("Conflict review expects a user prompt as the last message.")
    review_messages[-1]["content"] += "\n\n" + review
    return review_messages


def build_support_review_messages(
    messages: list[dict],
    support_status: dict,
    support_text: str,
) -> list[dict]:
    """Ask a fresh LLM to review an active call lacking direct local support."""
    review_messages = [dict(message) for message in messages]
    if not review_messages or review_messages[-1].get("role") != "user":
        raise ValueError("Support review expects a user prompt as the last message.")
    review = f"""
SUPPORT-COVERAGE REVIEW
The first-stage panel suggested active. A training-only exact-core R-group
audit found no measured active reference with the test's exact key value
({support_status.get('query_key_value')}) at the most class-discriminative
variable site ({support_status.get('key_site')}). This does not prove
inactivity: it means the active call is an extrapolation from a core edit or
a different substituent. Active key values were
{support_status.get('active_key_values')}; inactive key values were
{support_status.get('inactive_key_values')}. Exact-core measured references:
{support_status.get('exact_core_reference_count')}.

Reassess the test from the measured structures and the exact-site evidence
below. Return active only if a measured active reference or a clear same-assay
local trend covers the test's exact local change; otherwise return inactive or
Uncertain. The support table is not a vote, and the number of references must
not decide the class.

{support_text}
"""
    content = review_messages[-1].get("content", "")
    marker = "\nQUESTION\n"
    if content.count(marker) == 1:
        review_messages[-1]["content"] = content.replace(
            marker, f"\n{review}\n{marker}", 1
        )
    else:
        review_messages[-1]["content"] = content + "\n\n" + review
    return review_messages


def should_request_conflict_review(
    panel_result: FinalChoice | None,
    controls: dict,
) -> bool:
    """Only trigger when both LLM and retrieval produce opposing binary labels."""
    retrieval_label = controls.get("similarity_vote_label")
    return bool(
        panel_result is not None
        and panel_result.parsed_ok
        and panel_result.label in CLASSES
        and retrieval_label in CLASSES
        and panel_result.label != retrieval_label
    )


def validate_reusable_panel_run(
    source_dir: Path,
    args: argparse.Namespace,
    context_sha256: str,
) -> dict:
    """Reject reuse unless the recorded first-stage run matches this panel setup."""
    summary_path = source_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Reusable panel run lacks {summary_path}.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    route = summary.get("route") or {}
    if summary.get("status") != "complete":
        raise ValueError("Reusable panel run is not marked complete.")
    if (
        route.get("base_url") != ROUTE["base_url"]
        or route.get("model_name") != ROUTE["model_name"]
    ):
        raise ValueError("Reusable panel run uses a different API route.")
    if summary.get("task_context_sha256") != context_sha256:
        raise ValueError("Reusable panel run has a different frozen task context.")

    settings = summary.get("settings") or {}
    expected = {
        "outer": "leave-one-canonical-molecule-group-out",
        "temperature": 0.0,
        "max_tokens": ROUTE["max_tokens"],
        "response_format": not args.no_response_format,
        "extra_refs": args.extra_refs,
        "verified_extra_refs": args.verified_extra_refs,
        "extra_context_refs": args.extra_context_refs,
        "gate_extra_refs": args.gate_extra_refs,
        "pose_ensemble_evidence": bool(args.pose_ensemble_evidence),
        "pair_strategy": args.pair_strategy,
        "pair_similarity_mode": args.pair_similarity_mode,
        "panel_similarity_mode": args.panel_similarity_mode,
        "class_prior": not args.no_class_prior,
        "structural_differences": not args.no_structural_diff,
        "local_evidence": args.local_evidence,
        "assay_cliff_context": args.assay_cliff_context,
        "local_sar_landscape": args.local_sar_landscape,
        "mms_series_evidence": args.mms_series_evidence,
        "local_regression": args.local_regression,
        "sidechain_evidence": args.sidechain_evidence,
        "invariant_sidechain_neighbors": args.invariant_sidechain_neighbors,
        "sidechain_min_fragments": args.sidechain_min_fragments,
        "local_analog_evidence": args.local_analog_evidence,
        "stereo_transfer": args.stereo_transfer,
        "one_fragment_cliff": args.one_fragment_cliff,
        "stereo_gated_pair": args.stereo_gated_pair,
        "halogen_gated_view": args.halogen_gated_view,
        "halogen_deletion_view": args.halogen_deletion_view,
        "assay_mmp_contrast_card": args.assay_mmp_contrast_card,
        "adjudicate_views": args.adjudicate_views,
        "view_adjudication_repeats": args.view_adjudication_repeats,
        "stereo_context_view": args.stereo_context_view,
        "functional_groups": not args.no_functional_groups,
        "bond_signature": not args.no_bond_signature,
        "linker_type": not args.no_linker_type,
        "same_scaffold_table": not args.no_same_scaffold_table,
        "constitutional_isomers": args.constitutional_isomers,
        "strict_constitutional_isomers": args.strict_constitutional_isomers,
        "retrieval_consistency": args.retrieval_consistency,
        "assume_shared_series": args.assume_shared_series,
        "class_contrast_features": not args.no_class_contrast_features,
        "functional_group_neighbors": args.functional_group_neighbors,
        "pharmacophore_neighbors": args.pharmacophore_neighbors,
        "local_site_support": args.local_site_support,
        "local_site_review": args.local_site_review,
        "local_site_review_repeats": args.local_site_review_repeats,
        "functional_gate": args.functional_gate,
        "functional_max_support": args.functional_max_support,
        "auxiliary": args.auxiliary,
        "topology": args.topology,
        "local_pair_similarity_floor": args.local_pair_similarity_floor,
        "locality_panel": args.locality_panel,
        "natural_neighborhood_panel": args.natural_neighborhood_panel,
        "boundary_potency_panel": args.boundary_potency_panel,
        "natural_neighborhood_size": args.natural_neighborhood_size,
        "activity_weighted_retrieval": args.activity_weighted_retrieval,
        "activity_weighted_morgan_radius": args.activity_weighted_morgan_radius,
        "panel_mmr_relevance_weight": args.panel_mmr_relevance_weight,
        "panel": args.panel or args.panel_only,
        "panel_only": args.panel_only,
        "panel_size": args.panel_size,
        "auto_panel_size": args.auto_panel_size,
        "panel_repeats": args.panel_repeats,
        "force_panel_decision": args.force_panel_decision,
        "local_only": args.local_only,
    }
    legacy_defaults = {
        "activity_weighted_morgan_radius": 2,
        "verified_extra_refs": False,
        "mms_series_evidence": False,
        "assay_mmp_contrast_card": False,
        "local_pair_similarity_floor": 0.0,
        "locality_panel": False,
        "natural_neighborhood_panel": False,
        "natural_neighborhood_size": 4,
        "activity_weighted_retrieval": False,
    }
    mismatched = {}
    for key, value in expected.items():
        recorded = settings.get(key, legacy_defaults.get(key))
        if recorded != value:
            mismatched[key] = (recorded, value)
    if mismatched:
        raise ValueError(f"Reusable panel settings differ from this run: {mismatched}")
    return summary


def restore_panel_results(
    rows: list[dict],
    folds: list[int],
    records,
    dataset: str,
    panel_members: dict[int, tuple[list[int], list[int]]],
    panel_retrieval_audit: dict[int, dict],
    panel_similarity_functions: dict,
    judge: PairwiseReferenceJudge,
    panel_repeats: int,
    strict_panel_vote_majority: bool = False,
) -> dict[int, list[FinalChoice]]:
    """Reuse only panel judgments whose folds and retrieved evidence match exactly."""
    by_fold = {}
    for row in rows:
        fold = int(row["fold"])
        if fold in by_fold:
            raise ValueError(f"Duplicate reused panel fold for {dataset}: {fold}")
        by_fold[fold] = row

    restored = {}
    for fold in folds:
        source = by_fold.get(fold)
        if source is None:
            raise ValueError(f"Missing reused panel row for {dataset} fold {fold}.")
        if (
            source.get("dataset") != dataset
            or source.get("sample_id") != f"C{fold + 1:02d}"
            or source.get("true") != records[fold].label
        ):
            raise ValueError(f"Reused panel molecule identity differs for {dataset} fold {fold}.")
        active_panel, inactive_panel = panel_members[fold]
        expected_members = {"active": active_panel, "inactive": inactive_panel}
        if source.get("panel_members") != expected_members:
            raise ValueError(f"Reused retrieved references differ for {dataset} fold {fold}.")
        if source.get("retrieval_audit") != panel_retrieval_audit.get(fold):
            raise ValueError(f"Reused retrieval-weight audit differs for {dataset} fold {fold}.")
        controls = judge.panel_controls(
            records,
            dataset,
            fold,
            active_panel,
            inactive_panel,
            similarity_fn=panel_similarity_functions.get(fold),
        )
        if source.get("panel_controls") != controls:
            raise ValueError(f"Reused no-LLM panel control differs for {dataset} fold {fold}.")
        serialized = source.get("panel_repeats") or []
        if len(serialized) != panel_repeats:
            raise ValueError(
                f"Expected {panel_repeats} reused panel judgments for {dataset} fold {fold}; "
                f"found {len(serialized)}."
            )
        restored[fold] = [FinalChoice(**choice) for choice in serialized]
        aggregate = aggregate_panel_results(
            restored[fold],
            strict_uncertainty_majority=strict_panel_vote_majority,
        )
        if aggregate is None or (
            not strict_panel_vote_majority
            and (
                aggregate.label != source.get("panel_label")
                or not math.isclose(
                    aggregate.confidence,
                    float(source.get("panel_confidence") or 0.0),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            )
        ):
            raise ValueError(f"Reused panel aggregate differs for {dataset} fold {fold}.")
    return restored


def evaluate_task(
    dataset: str,
    records,
    molecule_groups: list[str],
    judge: PairwiseReferenceJudge,
    *,
    context_records,
    n_test: int,
    repeats: int,
    max_workers: int,
    smoke: int | None,
    selected_folds: list[int] | None,
    adjudicate: bool,
    adjudicate_all: bool,
    randomize_sides: bool,
    pair_order_ensemble: bool,
    pointwise_structure_analysis: bool,
    llm_select_reference_pairs: bool,
    panel: bool,
    panel_only: bool,
    panel_size: int,
    panel_repeats: int,
    panel_similarity_mode: str,
    assay_mmp_contrast_card: bool,
    strict_panel_vote_majority: bool,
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
    adjudicate_views: bool,
    view_adjudication_repeats: int,
    stereo_context_view: bool,
    nearest_view: bool,
    nearest_size: int,
    n_original: int,
    locality_panel: bool,
    natural_neighborhood_panel: bool = False,
    boundary_potency_panel: bool = False,
    natural_neighborhood_size: int = 4,
    activity_weighted_retrieval: bool = False,
    activity_weighted_morgan_radius: int = 2,
    panel_mmr_relevance_weight: float | None = None,
    conflict_review: bool = False,
    blind_conflict_review: bool = False,
    blind_review_repeats: int = 1,
    blind_conflict_adjudication: bool = False,
    retrieval_aware_adjudication: bool = False,
    gate_extra_refs: bool,
    extra_ref_min_similarity: float,
    panel_checkpoint_dir: Path,
    resume_panel: bool,
    source_fingerprint: str,
    reuse_panel_rows: list[dict] | None = None,
    pose_ensemble_evidence: dict | None = None,
    crossfit_error_casebook: bool = False,
    casebook_cases_per_class: int = 2,
    boundary_support_evidence: dict | None = None,
    boundary_support_panel: bool = False,
    local_site_review: bool = False,
    local_site_review_repeats: int = 3,
) -> tuple[list[dict], list[dict]]:
    folds = []
    seen_groups = set()
    for fold in range(n_test):
        group = molecule_groups[fold]
        if group not in seen_groups:
            seen_groups.add(group)
            folds.append(fold)
    if smoke is not None:
        folds = folds[:smoke]
    if selected_folds is not None:
        invalid = [fold for fold in selected_folds if fold < 0 or fold >= n_test]
        if invalid:
            raise ValueError(f"Invalid fold selection for {dataset}: {invalid}")
        selected_groups = {
            molecule_groups[fold] for fold in selected_folds
        }
        folds = [
            fold
            for fold in folds
            if molecule_groups[fold] in selected_groups
        ]
    prepared = {}
    jobs = []
    reverse_jobs = []
    pointwise_jobs = []
    reference_selection_calls = []
    pointwise_cards: dict[tuple[int, int], PointwiseStructureCard] = {}
    invalid_pointwise_pairs: dict[tuple[int, int], str] = {}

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
        indices = outer_train_indices(molecule_groups, fold)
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
        selection_record = None
        if (
            llm_select_reference_pairs
            and not no_pairs
            and not panel_only
            and not (stereo_gated_pair and fold not in gated_folds)
        ):
            candidate_pool_size = max(judge.n_pairs, 4 * judge.n_pairs)
            candidate_pairs = judge.select_pairs(
                records,
                fold,
                train_idx,
                candidate_pool_size,
                strategy=judge.pair_strategy,
                similarity_mode=judge.pair_similarity_mode,
            )
            if len(candidate_pairs) >= judge.n_pairs:
                selection = judge.select_reference_pairs(
                    records,
                    fold,
                    candidate_pairs,
                    n_selected=judge.n_pairs,
                    tag=f"{dataset}:{fold}",
                )
                pairs = [
                    candidate_pairs[index]
                    for index in selection["selected_candidate_indices"]
                ]
                selection_record = {
                    "method": "LLM selected anonymous structure-only contrasts from the outer-training fold",
                    "candidate_pool_size": len(candidate_pairs),
                    "candidate_pairs": [
                        {
                            "candidate_index": index,
                            "active_ref": active_ref,
                            "inactive_ref": inactive_ref,
                            "numeric_rank_score_hidden_from_selector": score,
                        }
                        for index, (active_ref, inactive_ref, score) in enumerate(
                            candidate_pairs
                        )
                    ],
                    "selected_pair_ids": selection["selected_pair_ids"],
                    "selected_candidate_indices": selection[
                        "selected_candidate_indices"
                    ],
                    "parsed": selection["parsed"],
                    "parsed_ok": selection["parsed_ok"],
                    "raw_response": selection["raw_response"],
                    "call": selection["call"],
                    "attempts": selection["attempts"],
                    "messages": selection["messages"],
                    "display_to_candidate": selection[
                        "display_to_candidate"
                    ],
                    "error": selection["error"],
                    "label_direction_hidden": True,
                    "potency_hidden": True,
                    "assay_identity_hidden": True,
                    "candidate_construction_used_training_labels": True,
                }
                reference_selection_calls.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "reference_selection",
                        "parsed_ok": selection["parsed_ok"],
                        "error": selection["error"],
                        "selected_pair_ids": selection["selected_pair_ids"],
                        "selected_candidate_indices": selection[
                            "selected_candidate_indices"
                        ],
                        "attempts": selection["attempts"],
                        **selection["call"],
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} reference selection: "
                    f"{selection['selected_pair_ids']}"
                    + (f" ERROR={selection['error']}" if selection["error"] else ""),
                    flush=True,
                )
            else:
                pairs = []
                selection_record = {
                    "method": "LLM selected anonymous structure-only contrasts from the outer-training fold",
                    "candidate_pool_size": len(candidate_pairs),
                    "candidate_pairs": [],
                    "selected_pair_ids": [],
                    "selected_candidate_indices": [],
                    "parsed_ok": False,
                    "error": "too few candidate pairs for the requested selection",
                    "label_direction_hidden": True,
                    "potency_hidden": True,
                    "assay_identity_hidden": True,
                    "candidate_construction_used_training_labels": True,
                }
        else:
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
                    similarity_mode=judge.pair_similarity_mode,
                )
            )
        prepared[fold] = {
            "pairs": pairs,
            "reference_selection": selection_record,
        }
        if pointwise_structure_analysis and pairs:
            reference_indices = sorted(
                {ref_idx for pair in pairs for ref_idx in pair[:2]}
            )
            for reference_idx in reference_indices:
                messages = judge.build_pointwise_structure_prompt(
                    records,
                    fold,
                    reference_idx,
                )
                pointwise_jobs.append((fold, reference_idx, messages))

    call_audit = list(reference_selection_calls)
    if pointwise_jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.analyze_structure_pointwise,
                    messages,
                    reference_idx=reference_idx,
                    tag=f"{dataset}:{fold}:ref{reference_idx}",
                ): (fold, reference_idx)
                for fold, reference_idx, messages in pointwise_jobs
            }
            for future in as_completed(future_map):
                fold, reference_idx = future_map[future]
                card = future.result()
                pointwise_cards[(fold, reference_idx)] = card
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "pointwise_structure",
                        "reference_idx": reference_idx,
                        "analogy_level": card.analogy_level,
                        "confidence": card.confidence,
                        "parsed_ok": card.parsed_ok,
                        "error": card.error,
                        "attempts": card.attempts,
                        **card.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} structure ref "
                    f"{reference_idx}: {card.analogy_level} "
                    f"({card.confidence:.2f})"
                    + (f" ERROR={card.error}" if card.error else ""),
                    flush=True,
                )

    for fold in folds:
        pairs = prepared[fold]["pairs"]
        if not no_pairs and (
            not panel_only or stereo_gated_pair
        ) and pairs:
            train_idx = train_indices(fold)
            fold_cards = {
                reference_idx: card
                for (card_fold, reference_idx), card in pointwise_cards.items()
                if card_fold == fold
            }
            for pair_id, (a, i, score) in enumerate(pairs):
                if pointwise_structure_analysis and any(
                    ref_idx not in fold_cards or not fold_cards[ref_idx].parsed_ok
                    for ref_idx in (a, i)
                ):
                    invalid_pointwise_pairs[(fold, pair_id)] = (
                        "pointwise structure analysis unavailable; pair judgment "
                        "skipped without fallback"
                    )
                    continue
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
                    excluded_reference_indices={
                        ref_idx
                        for selected_pair in pairs
                        for ref_idx in selected_pair[:2]
                    },
                    pair_similarity_mode=judge.pair_similarity_mode,
                    pointwise_structure_cards=(
                        fold_cards if pointwise_structure_analysis else None
                    ),
                )
                if pose_ensemble_evidence is not None:
                    _append_pose_ensemble_evidence(
                        messages,
                        pose_ensemble_evidence,
                        fold,
                        a,
                        i,
                        active_side,
                    )
                if boundary_support_evidence is not None:
                    _append_boundary_support_evidence(
                        messages,
                        boundary_support_evidence[fold],
                        records,
                        fold,
                        train_idx,
                    )
                for repeat in range(repeats):
                    jobs.append(
                        (fold, pair_id, repeat, a, i, active_side, messages)
                    )
                    if pair_order_ensemble:
                        reverse_side = "B" if active_side == "A" else "A"
                        reverse_messages = judge.build_prompt(
                            dataset,
                            records,
                            fold,
                            a,
                            i,
                            score,
                            train_idx=train_idx,
                            active_side=reverse_side,
                            excluded_reference_indices={
                                ref_idx
                                for selected_pair in pairs
                                for ref_idx in selected_pair[:2]
                            },
                            pair_similarity_mode=judge.pair_similarity_mode,
                            pointwise_structure_cards=(
                                fold_cards if pointwise_structure_analysis else None
                            ),
                        )
                        if pose_ensemble_evidence is not None:
                            _append_pose_ensemble_evidence(
                                reverse_messages,
                                pose_ensemble_evidence,
                                fold,
                                a,
                                i,
                                reverse_side,
                            )
                        if boundary_support_evidence is not None:
                            _append_boundary_support_evidence(
                                reverse_messages,
                                boundary_support_evidence[fold],
                                records,
                                fold,
                                train_idx,
                            )
                        reverse_jobs.append(
                            (
                                fold,
                                pair_id,
                                repeat,
                                a,
                                i,
                                reverse_side,
                                reverse_messages,
                            )
                        )

    choices: dict[tuple[int, int, int], PairChoice] = {}
    single_order_choices = choices
    reverse_choices: dict[tuple[int, int, int], PairChoice] = {}
    for (fold, pair_id), error in invalid_pointwise_pairs.items():
        active_ref, inactive_ref, _ = prepared[fold]["pairs"][pair_id]
        active_side = (
            "A"
            if not randomize_sides or (fold + pair_id) % 2 == 0
            else "B"
        )
        for repeat in range(repeats):
            choices[(fold, pair_id, repeat)] = PairChoice(
                pair_id=pair_id,
                active_ref=active_ref,
                inactive_ref=inactive_ref,
                choice="Uncertain",
                confidence=0.0,
                parsed={},
                raw_response="",
                call={},
                parsed_ok=False,
                error=error,
                active_side=active_side,
            )
        call_audit.append(
            {
                "dataset": dataset,
                "fold": fold,
                "stage": "pair_skipped_pointwise_failure",
                "pair_id": pair_id,
                "active_ref": active_ref,
                "inactive_ref": inactive_ref,
                "parsed_ok": False,
                "error": error,
                "numeric_fallback": False,
            }
        )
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

    if reverse_jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge,
                    messages,
                    pair_id=pair_id,
                    active_ref=a,
                    inactive_ref=i,
                    tag=f"{dataset}:{fold}:pair{pair_id}:r{repeat}:swapped",
                    active_side=active_side,
                ): (fold, pair_id, repeat)
                for fold, pair_id, repeat, a, i, active_side, messages
                in reverse_jobs
            }
            for future in as_completed(future_map):
                fold, pair_id, repeat = future_map[future]
                choice = future.result()
                reverse_choices[(fold, pair_id, repeat)] = choice
                call_audit.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "stage": "pair_order_swap",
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
                    f"{dataset} fold {fold + 1}/{n_test} pair {pair_id} "
                    f"r{repeat} swapped: {choice.choice} "
                    f"({choice.confidence:.2f})"
                    + (f" ERROR={choice.error}" if choice.error else ""),
                    flush=True,
                )

    if pair_order_ensemble:
        order_balanced_choices = {}
        for key, forward in single_order_choices.items():
            reverse = reverse_choices[key]

            def usable(result: PairChoice) -> bool:
                return result.parsed_ok and not bool(
                    (result.call or {}).get("truncated")
                )

            forward_class = (
                judge.aggregate([forward])[0]
                if usable(forward)
                else "Inconclusive"
            )
            reverse_class = (
                judge.aggregate([reverse])[0]
                if usable(reverse)
                else "Inconclusive"
            )
            both_usable = usable(forward) and usable(reverse)
            agrees = (
                both_usable
                and forward_class in CLASSES
                and forward_class == reverse_class
            )
            if agrees:
                choice_code = "A" if forward_class == "active" else "B"
                confidence = (forward.confidence + reverse.confidence) / 2.0
                error = None
            elif both_usable:
                choice_code = "Uncertain"
                confidence = 0.0
                error = None
            else:
                choice_code = "Uncertain"
                confidence = 0.0
                error = "one_or_both_pair_orientations_unusable"
            order_balanced_choices[key] = PairChoice(
                pair_id=forward.pair_id,
                active_ref=forward.active_ref,
                inactive_ref=forward.inactive_ref,
                choice=choice_code,
                confidence=confidence,
                parsed={
                    "choice": choice_code,
                    "forward_class": forward_class,
                    "reverse_class": reverse_class,
                    "reference_identity_agrees": agrees,
                },
                raw_response=json.dumps(
                    {
                        "forward": forward.raw_response,
                        "reverse": reverse.raw_response,
                    },
                    ensure_ascii=False,
                ),
                call={
                    "aggregation": "strict_reference_identity_agreement_across_pair_orders",
                    "forward_call_id": (forward.call or {}).get("call_id"),
                    "reverse_call_id": (reverse.call or {}).get("call_id"),
                },
                parsed_ok=both_usable,
                error=error,
                active_side="A",
            )
        choices = order_balanced_choices

    panel_results: dict[int, list[FinalChoice]] = {}
    panel_members: dict[int, tuple[list[int], list[int]]] = {}
    panel_messages_by_fold: dict[int, list[dict]] = {}
    support_reviews: dict[int, FinalChoice] = {}
    support_review_repeats: dict[int, list[tuple[int, FinalChoice]]] = {}
    support_review_aggregation: dict[int, dict] = {}
    support_review_context: dict[int, dict] = {}
    conflict_reviews: dict[int, FinalChoice] = {}
    conflict_review_repeats: dict[int, list[tuple[int, FinalChoice]]] = {}
    conflict_review_aggregation: dict[int, dict] = {}
    conflict_review_context: dict[int, dict] = {}
    panel_similarity_functions = {}
    panel_retrieval_audit = {}
    if panel or panel_only:
        panel_jobs = []
        for fold in folds:
            train_idx = train_indices(fold)
            similarity_fn = None
            record_similarity_fn = None
            if panel_similarity_mode != "morgan":
                record_similarity_fn = lambda a, b: _pair_retrieval_similarity(
                    a, b, panel_similarity_mode
                )
                panel_retrieval_audit[fold] = {
                    "method": f"classwise_top_{panel_similarity_mode}_v1",
                    "panel_selector": "classwise_top_similarity_v1",
                    "similarity": (
                        "frozen MoLFormer cosine"
                        if panel_similarity_mode == "molformer-cosine"
                        else "RDKit chiral AtomPair Tanimoto"
                    ),
                    "training_reference_count": len(train_idx),
                    "training_reference_sha256": hashlib.sha256(
                        "\n".join(
                            f"{records[idx].canonical}\t{records[idx].label}"
                            for idx in sorted(train_idx)
                        ).encode("utf-8")
                    ).hexdigest(),
                }
            if activity_weighted_retrieval:
                weights = fit_activity_bit_weights(records, train_idx)
                similarity_fn = lambda a, b, weights=weights: (
                    activity_weighted_tanimoto(a, b, weights)
                )
                training_signature = "\n".join(
                    f"{records[idx].canonical}\t{records[idx].label}"
                    for idx in sorted(train_idx)
                )
                panel_retrieval_audit[fold] = {
                    "method": (
                        "laplace_activity_frequency_weighted_morgan_tanimoto_v1"
                    ),
                    "panel_selector": (
                        "within_class_mmr_v1"
                        if panel_mmr_relevance_weight is not None
                        else "classwise_top_similarity_v1"
                    ),
                    "panel_mmr_relevance_weight": panel_mmr_relevance_weight,
                    "panel_mmr_redundancy_fingerprint": (
                        "Morgan radius-2 Tanimoto"
                        if panel_mmr_relevance_weight is not None
                        else None
                    ),
                    "morgan_radius": activity_weighted_morgan_radius,
                    "fingerprint_family": (
                        "ECFP2" if activity_weighted_morgan_radius == 1 else "ECFP4"
                    ),
                    "training_reference_count": len(train_idx),
                    "training_active_count": sum(
                        records[idx].label == "active" for idx in train_idx
                    ),
                    "training_inactive_count": sum(
                        records[idx].label == "inactive" for idx in train_idx
                    ),
                    "training_reference_sha256": hashlib.sha256(
                        training_signature.encode("utf-8")
                    ).hexdigest(),
                    "weight_vector_sha256": hashlib.sha256(
                        np.asarray(weights, dtype=np.float64).tobytes()
                    ).hexdigest(),
                    "weight_min": float(np.min(weights)),
                    "weight_max": float(np.max(weights)),
                }
            panel_similarity_functions[fold] = similarity_fn
            if natural_neighborhood_panel:
                ranked = sorted(
                    train_idx,
                    key=lambda idx: (
                        -tanimoto(
                            records[fold].retrieval_fingerprint,
                            records[idx].retrieval_fingerprint,
                        ),
                        idx,
                    ),
                )
                natural_panel = ranked[:natural_neighborhood_size]
                active_panel = [
                    idx for idx in natural_panel if records[idx].label == "active"
                ]
                inactive_panel = [
                    idx for idx in natural_panel if records[idx].label == "inactive"
                ]
                panel_retrieval_audit[fold] = {
                    "method": "top_n_same_assay_morgan_neighbors_without_class_quota_v1",
                    "requested_total_references": natural_neighborhood_size,
                    "selected_total_references": len(natural_panel),
                    "selected_active_references": len(active_panel),
                    "selected_inactive_references": len(inactive_panel),
                    "selected_indices": natural_panel,
                    "training_reference_count": len(train_idx),
                    "training_reference_sha256": hashlib.sha256(
                        "\n".join(
                            f"{records[idx].canonical}\t{records[idx].label}"
                            for idx in sorted(train_idx)
                        ).encode("utf-8")
                    ).hexdigest(),
                }
            elif panel_mmr_relevance_weight is not None:
                active_panel, inactive_panel = judge.select_mmr_panel(
                    records,
                    fold,
                    train_idx,
                    n_per_class=panel_size,
                    similarity_fn=similarity_fn,
                    relevance_weight=panel_mmr_relevance_weight,
                )
            elif boundary_potency_panel:
                active_panel, inactive_panel = (
                    judge.select_boundary_potency_panel(
                        records,
                        fold,
                        train_idx,
                        n_per_class=panel_size,
                        similarity_fn=similarity_fn,
                    )
                )
            elif locality_panel:
                active_panel, inactive_panel = judge.select_locality_panel(
                    records,
                    fold,
                    train_idx,
                    n_per_class=panel_size,
                )
            else:
                active_panel, inactive_panel = judge.select_panel(
                    records,
                    fold,
                    train_idx,
                    n_per_class=panel_size,
                    similarity_fn=similarity_fn,
                    record_similarity_fn=record_similarity_fn,
                )
            panel_members[fold] = (active_panel, inactive_panel)
            if assay_mmp_contrast_card:
                cards = judge.assay_terminal_halogen_mmp_cards(
                    records[fold],
                    records,
                    active_panel + inactive_panel,
                )
                panel_retrieval_audit.setdefault(fold, {})[
                    "assay_mmp_contrast_card"
                ] = {
                    "method": "exact same-assay one-terminal-halogen graph match",
                    "selected_panel_references_only": True,
                    "query_label_used_for_selection": False,
                    "cards": cards,
                }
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
                    retrieval_similarity_fn=similarity_fn,
                    record_retrieval_similarity_fn=record_similarity_fn,
                    retrieval_morgan_radius=activity_weighted_morgan_radius,
                )
            if boundary_support_panel and boundary_support_evidence is not None:
                _append_boundary_support_evidence(
                    messages,
                    boundary_support_evidence[fold],
                    records,
                    fold,
                    train_idx,
                )
            panel_messages_by_fold[fold] = messages
            if reuse_panel_rows is None:
                for repeat in range(panel_repeats):
                    panel_jobs.append((fold, repeat, messages))
        for fold, repeat, messages in panel_jobs:
            run_panel_judgment(
                judge, messages, tag=f"{dataset}:{fold}:panel:r{repeat}",
                force_decision=force_panel_decision,
                checkpoint=panel_checkpoint_dir / f"fold-{fold:05d}-repeat-{repeat:03d}.json",
                resume=resume_panel, source_fingerprint=source_fingerprint, check_only=True,
            )
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    run_panel_judgment,
                    judge,
                    messages,
                    tag=f"{dataset}:{fold}:panel:r{repeat}",
                    force_decision=force_panel_decision,
                    checkpoint=panel_checkpoint_dir / f"fold-{fold:05d}-repeat-{repeat:03d}.json",
                    resume=resume_panel,
                    source_fingerprint=source_fingerprint,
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
                        "attempts": result.attempts,
                        **result.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} panel r{repeat}: "
                    f"{result.label} ({result.confidence:.2f})"
                    + (f" ERROR={result.error}" if result.error else ""),
                    flush=True,
                )

        if reuse_panel_rows is not None:
            panel_results.update(
                restore_panel_results(
                    reuse_panel_rows,
                    folds,
                    records,
                    dataset,
                    panel_members,
                    panel_retrieval_audit,
                    panel_similarity_functions,
                    judge,
                    panel_repeats,
                    strict_panel_vote_majority,
                )
            )

        if local_site_review:
            review_jobs = []
            for fold in folds:
                panel_result = aggregate_panel_results(
                    panel_results.get(fold, []),
                    strict_uncertainty_majority=strict_panel_vote_majority,
                )
                if (
                    panel_result is None
                    or not panel_result.parsed_ok
                    or panel_result.label != "active"
                ):
                    continue
                train_idx = train_indices(fold)
                support_status = judge._local_site_support_status(
                    records[fold], records, train_idx
                )
                support_text = judge._local_site_support_evidence(
                    records[fold], records, train_idx
                )
                support_review_context[fold] = {
                    "panel_label": panel_result.label,
                    "panel_confidence": panel_result.confidence,
                    "support_status": support_status,
                    "support_text": support_text,
                    "trigger": "panel_active_without_exact_active_key_site_match",
                }
                if support_status.get("direct_active_match"):
                    continue
                messages = build_support_review_messages(
                    panel_messages_by_fold[fold],
                    support_status,
                    support_text,
                )
                for repeat in range(local_site_review_repeats):
                    tag = f"{dataset}:{fold}:support-review:r{repeat}"
                    checkpoint = panel_checkpoint_dir / (
                        f"fold-{fold:05d}-support-review-"
                        f"repeat-{repeat + 1:02d}.json"
                    )
                    run_panel_judgment(
                        judge,
                        messages,
                        tag=tag,
                        force_decision=force_panel_decision,
                        checkpoint=checkpoint,
                        resume=resume_panel,
                        source_fingerprint=source_fingerprint,
                        check_only=True,
                    )
                    review_jobs.append((fold, repeat, messages, tag, checkpoint))

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        run_panel_judgment,
                        judge,
                        messages,
                        tag=tag,
                        force_decision=force_panel_decision,
                        checkpoint=checkpoint,
                        resume=resume_panel,
                        source_fingerprint=source_fingerprint,
                    ): (fold, repeat)
                    for fold, repeat, messages, tag, checkpoint in review_jobs
                }
                for future in as_completed(future_map):
                    fold, repeat = future_map[future]
                    result = future.result()
                    support_review_repeats.setdefault(fold, []).append(
                        (repeat, result)
                    )
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "support_review",
                            "review_repeat": repeat + 1,
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            "attempts": result.attempts,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} support review "
                        f"r{repeat + 1}: {result.label} ({result.confidence:.2f})"
                        + (f" ERROR={result.error}" if result.error else ""),
                        flush=True,
                    )

            for fold, indexed_results in support_review_repeats.items():
                ordered_results = [
                    result
                    for _, result in sorted(indexed_results, key=lambda item: item[0])
                ]
                support_review_repeats[fold] = ordered_results
                aggregate, audit = aggregate_blind_conflict_reviews(
                    ordered_results,
                    requested_repeats=local_site_review_repeats,
                )
                support_review_aggregation[fold] = audit
                if aggregate is not None:
                    support_reviews[fold] = aggregate

        if conflict_review:
            review_jobs = []
            for fold in folds:
                repeats_for_fold = panel_results.get(fold, [])
                panel_result = aggregate_panel_results(
                    repeats_for_fold,
                    strict_uncertainty_majority=strict_panel_vote_majority,
                )
                active_panel, inactive_panel = panel_members.get(fold, ([], []))
                controls = judge.panel_controls(
                    records,
                    dataset,
                    fold,
                    active_panel,
                    inactive_panel,
                    similarity_fn=panel_similarity_functions.get(fold),
                )
                if not should_request_conflict_review(panel_result, controls):
                    continue
                review_source_messages = panel_messages_by_fold[fold]
                if blind_conflict_review:
                    train_idx = train_indices(fold)
                    active_panel, inactive_panel = panel_members[fold]
                    review_source_messages = judge.build_panel_prompt(
                        dataset,
                        records,
                        fold,
                        train_idx,
                        active_panel,
                        inactive_panel,
                        retrieval_similarity_fn=panel_similarity_functions.get(fold),
                        include_retrieval_consistency=False,
                    )
                review_messages = build_conflict_review_messages(
                    review_source_messages,
                    repeats_for_fold,
                    panel_result,
                    controls,
                    blinded=blind_conflict_review,
                )
                conflict_review_context[fold] = {
                    "panel_label": panel_result.label,
                    "panel_confidence": panel_result.confidence,
                    "panel_vote_counts": {
                        label: sum(
                            result.parsed_ok and result.label == label
                            for result in repeats_for_fold
                        )
                        for label in (*CLASSES, "Uncertain")
                    },
                    "similarity_vote_label": controls[
                        "similarity_vote_label"
                    ],
                    "similarity_vote_confidence": controls[
                        "similarity_vote_confidence"
                    ],
                    "nearest_label": controls["nearest_label"],
                    "nearest_confidence": controls["nearest_confidence"],
                    "blind_review_repeats": (
                        blind_review_repeats if blind_conflict_review else 1
                    ),
                }
                n_review_repeats = (
                    blind_review_repeats if blind_conflict_review else 1
                )
                for repeat in range(n_review_repeats):
                    tag = f"{dataset}:{fold}:conflict-review"
                    if n_review_repeats > 1:
                        tag += f":repeat-{repeat + 1}"
                        checkpoint_name = (
                            f"fold-{fold:05d}-conflict-review-"
                            f"repeat-{repeat + 1:02d}.json"
                        )
                    else:
                        checkpoint_name = (
                            f"fold-{fold:05d}-conflict-review.json"
                        )
                    checkpoint = panel_checkpoint_dir / checkpoint_name
                    run_panel_judgment(
                        judge,
                        review_messages,
                        tag=tag,
                        force_decision=force_panel_decision,
                        checkpoint=checkpoint,
                        resume=resume_panel,
                        source_fingerprint=source_fingerprint,
                        check_only=True,
                    )
                    review_jobs.append(
                        (fold, repeat, review_messages, tag, checkpoint)
                    )

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        run_panel_judgment,
                        judge,
                        messages,
                        tag=tag,
                        force_decision=force_panel_decision,
                        checkpoint=checkpoint,
                        resume=resume_panel,
                        source_fingerprint=source_fingerprint,
                    ): (fold, repeat)
                    for fold, repeat, messages, tag, checkpoint in review_jobs
                }
                for future in as_completed(future_map):
                    fold, repeat = future_map[future]
                    result = future.result()
                    conflict_review_repeats.setdefault(fold, []).append(
                        (repeat, result)
                    )
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "conflict_review",
                            "review_repeat": repeat + 1,
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            "attempts": result.attempts,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} conflict review "
                        f"r{repeat + 1}: "
                        f"{result.label} ({result.confidence:.2f})"
                        + (f" ERROR={result.error}" if result.error else ""),
                        flush=True,
                    )

            for fold, indexed_results in conflict_review_repeats.items():
                ordered_results = [
                    result
                    for _, result in sorted(indexed_results, key=lambda item: item[0])
                ]
                conflict_review_repeats[fold] = ordered_results
                aggregate, audit = aggregate_blind_conflict_reviews(
                    ordered_results,
                    requested_repeats=(
                        blind_review_repeats if blind_conflict_review else 1
                    ),
                )
                conflict_review_aggregation[fold] = audit
                if aggregate is not None:
                    conflict_reviews[fold] = aggregate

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

    view_adjudication_results: dict[int, list[FinalChoice]] = {}
    if adjudicate_views and halogen_deletion_view:
        adjudication_jobs = []
        for fold in folds:
            panel_result = aggregate_panel_results(
                panel_results.get(fold, []),
                strict_uncertainty_majority=strict_panel_vote_majority,
            )
            deletion_result = aggregate_panel_results(
                halogen_deletion_results.get(fold, [])
            )
            if (
                panel_result is None
                or deletion_result is None
                or not panel_result.parsed_ok
                or not deletion_result.parsed_ok
                or panel_result.label not in CLASSES
                or deletion_result.label not in CLASSES
                or panel_result.label == deletion_result.label
            ):
                continue
            messages = judge.build_view_adjudication_prompt(
                dataset,
                records,
                fold,
                train_indices(fold),
                panel_result,
                deletion_result,
            )
            for repeat in range(view_adjudication_repeats):
                adjudication_jobs.append((fold, repeat, messages))
        if adjudication_jobs:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        judge.judge_panel,
                        messages,
                        tag=(
                            f"{dataset}:{fold}:view_adjudication:r{repeat}"
                        ),
                    ): (fold, repeat)
                    for fold, repeat, messages in adjudication_jobs
                }
                for future in as_completed(future_map):
                    fold, repeat = future_map[future]
                    result = future.result()
                    view_adjudication_results.setdefault(fold, []).append(
                        result
                    )
                    call_audit.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "stage": "view_adjudication",
                            "repeat": repeat,
                            "choice": result.label,
                            "confidence": result.confidence,
                            "parsed_ok": result.parsed_ok,
                            "error": result.error,
                            **result.call,
                        }
                    )
                    print(
                        f"{dataset} fold {fold + 1}/{n_test} "
                        f"view_adjudication r{repeat}: "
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
            if local_only:
                if locality_panel:
                    active_panel, inactive_panel = (
                        judge.select_locality_panel(
                            records,
                            fold,
                            train_idx,
                            n_per_class=potency_size,
                        )
                    )
                else:
                    active_panel, inactive_panel = judge.select_panel(
                        records,
                        fold,
                        train_idx,
                        n_per_class=potency_size,
                    )
                messages = judge.build_local_prompt(
                    dataset,
                    records,
                    fold,
                    train_idx,
                )
                stage = "local_matched"
            else:
                messages = judge.build_potency_prompt(
                    dataset,
                    records,
                    fold,
                    active_panel,
                    inactive_panel,
                )
                stage = "potency"
            potency_jobs.append((fold, messages))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    judge.judge_panel,
                    messages,
                    tag=f"{dataset}:{fold}:{stage}",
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
                        "stage": stage,
                        "choice": result.label,
                        "confidence": result.confidence,
                        "parsed_ok": result.parsed_ok,
                        "error": result.error,
                        **result.call,
                    }
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} {stage}: "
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
            panel_result = aggregate_panel_results(
                panel_results.get(fold, []),
                strict_uncertainty_majority=strict_panel_vote_majority,
            )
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
    crossfit_casebooks = {}
    casebook_nearest_labels = {}
    if adjudicate and not panel_only and jobs:
        if crossfit_error_casebook:
            for fold in folds:
                casebook, nested_calls, nearest_label = (
                    build_crossfit_error_casebook(
                        dataset,
                        records,
                        molecule_groups,
                        fold,
                        train_indices(fold),
                        judge,
                        n_pairs=judge.n_pairs,
                        repeats=repeats,
                        max_workers=max_workers,
                        cases_per_class=casebook_cases_per_class,
                        randomize_sides=randomize_sides,
                    )
                )
                crossfit_casebooks[fold] = casebook
                casebook_nearest_labels[fold] = nearest_label
                call_audit.extend(nested_calls)
                valid_cases = sum(
                    case.get("eligible_for_prompt", False)
                    for case in casebook
                )
                print(
                    f"{dataset} fold {fold + 1}/{n_test} crossfit casebook: "
                    f"{valid_cases}/{len(casebook)} usable same-assay cases",
                    flush=True,
                )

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
            if fold_label == "Inconclusive" or adjudicate_all:
                train_idx = train_indices(fold)
                messages = judge.build_adjudication_prompt(
                    dataset,
                    records,
                    fold,
                    train_idx,
                    pair_data,
                    pair_choices,
                    retrieval_aware=retrieval_aware_adjudication,
                    crossfit_cases=crossfit_casebooks.get(fold),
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
        pairwise_vote_label = label
        pairwise_vote_confidence = confidence
        single_order_fold_choices = (
            []
            if no_pairs or not pair_data
            else [
                single_order_choices[(fold, pair_id, repeat)]
                for pair_id in range(len(pair_data))
                for repeat in range(repeats)
            ]
        )
        single_order_label, single_order_confidence, _ = judge.aggregate(
            single_order_fold_choices
        )
        orientation_checks = []
        if pair_order_ensemble:
            for pair_id in range(len(pair_data)):
                for repeat in range(repeats):
                    forward = single_order_choices[(fold, pair_id, repeat)]
                    reverse = reverse_choices[(fold, pair_id, repeat)]
                    forward_ok = forward.parsed_ok and not bool(
                        (forward.call or {}).get("truncated")
                    )
                    reverse_ok = reverse.parsed_ok and not bool(
                        (reverse.call or {}).get("truncated")
                    )
                    if forward_ok and reverse_ok:
                        forward_class = judge.aggregate([forward])[0]
                        reverse_class = judge.aggregate([reverse])[0]
                        if forward_class in CLASSES and reverse_class in CLASSES:
                            orientation_checks.append(
                                forward_class == reverse_class
                            )
        pair_order_consistency = (
            float(np.mean(orientation_checks))
            if orientation_checks
            else None
        )
        final = adjudications.get(fold)
        if final is not None and final.parsed_ok:
            label = final.label
            confidence = final.confidence
        panel_repeats_for_fold = panel_results.get(fold, [])
        panel_result = aggregate_panel_results(
            panel_repeats_for_fold,
            strict_uncertainty_majority=strict_panel_vote_majority,
        )
        active_panel, inactive_panel = panel_members.get(
            fold, ([], [])
        )
        controls = judge.panel_controls(
            records,
            dataset,
            fold,
            active_panel,
            inactive_panel,
            similarity_fn=panel_similarity_functions.get(fold),
        )
        if panel_only and panel_result is not None and panel_result.parsed_ok:
            label = panel_result.label
            confidence = panel_result.confidence
        support_review_result = support_reviews.get(fold)
        if support_review_result is not None and support_review_result.parsed_ok:
            label = support_review_result.label
            confidence = support_review_result.confidence
        conflict_review_result = conflict_reviews.get(fold)
        if conflict_review_result is not None and conflict_review_result.parsed_ok:
            label = conflict_review_result.label
            confidence = conflict_review_result.confidence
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
        view_adjudication = aggregate_panel_results(
            view_adjudication_results.get(fold, [])
        )
        deletion_disagrees = bool(
            halogen_deletion_view
            and deletion_result is not None
            and deletion_result.parsed_ok
            and deletion_result.label in CLASSES
            and panel_result is not None
            and panel_result.parsed_ok
            and panel_result.label in CLASSES
            and deletion_result.label != panel_result.label
        )
        if adjudicate_views and deletion_disagrees:
            if (
                view_adjudication is not None
                and view_adjudication.parsed_ok
                and view_adjudication.label in CLASSES
            ):
                label = view_adjudication.label
                confidence = view_adjudication.confidence
        elif (
            halogen_deletion_view
            and deletion_result is not None
            and deletion_result.parsed_ok
            and deletion_result.label in CLASSES
            and deletion_result.confidence
            >= (
                0.5
                if panel_result is None
                or not panel_result.parsed_ok
                or panel_result.label not in CLASSES
                or deletion_result.label != panel_result.label
                else 0.6
            )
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
            judge.no_llm_choice(
                records, fold, a, i, similarity_mode=judge.pair_similarity_mode
            )
            for a, i, _ in pair_data
        ]
        pchembl_choices = [
            judge.no_llm_pchembl_choice(
                records,
                fold,
                dataset,
                a,
                i,
                similarity_mode=judge.pair_similarity_mode,
            )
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
        # Choices are in randomized prompt coordinates; recover the measured
        # class from the active reference's actual side for each pair.
        for choice, active_side in zip(no_llm_choices, pair_sides):
            predicted_class = _pair_side_class(choice, active_side)
            if predicted_class == "active":
                no_llm_weights["active"] += 1.0
            elif predicted_class == "inactive":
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
        pairwise_base_label = label
        blind_conflict_adjudication_result = None
        if (
            blind_conflict_adjudication
            and pairwise_base_label in CLASSES
            and no_llm_label in CLASSES
            and pairwise_base_label != no_llm_label
        ):
            messages = judge.build_blind_conflict_review_prompt(
                dataset,
                records,
                fold,
                train_indices(fold),
                pair_data,
            )
            review = judge.adjudicate(
                messages,
                tag=f"{dataset}:{fold}:blind-conflict-review",
            )
            blind_conflict_adjudication_result = {
                "trigger": "pairwise_llm_disagrees_with_similarity_only_control",
                "initial_pairwise_label": pairwise_base_label,
                "similarity_only_label": no_llm_label,
                **final_to_dict(review),
            }
            call_audit.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "stage": "blind_conflict_adjudication",
                    "choice": review.label,
                    "confidence": review.confidence,
                    "parsed_ok": review.parsed_ok,
                    "error": review.error,
                    "attempts": review.attempts,
                    **review.call,
                }
            )
            if review.parsed_ok and review.label in CLASSES:
                label = review.label
                confidence = review.confidence
            print(
                f"{dataset} fold {fold + 1}/{n_test} blind conflict review: "
                f"{review.label} ({review.confidence:.2f})"
                + (f" ERROR={review.error}" if review.error else ""),
                flush=True,
            )
        pchembl_weights = {"active": 0.0, "inactive": 0.0}
        pchembl_estimates = []
        for (choice, estimate), active_side in zip(pchembl_choices, pair_sides):
            predicted_class = _pair_side_class(choice, active_side)
            if predicted_class == "active":
                pchembl_weights["active"] += 1.0
            elif predicted_class == "inactive":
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
        if view_adjudication is not None and not view_adjudication.parsed_ok:
            flags.append("view_adjudication_parse_failure")
        if view_adjudication is not None and (
            view_adjudication.call or {}
        ).get("truncated"):
            flags.append("view_adjudication_truncated_response")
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
                "pairwise_base_label": pairwise_base_label,
                "pairwise_vote_label": pairwise_vote_label,
                "pairwise_vote_confidence": pairwise_vote_confidence,
                "pairwise_single_order_label": single_order_label,
                "pairwise_single_order_confidence": single_order_confidence,
                "pair_order_consistency": pair_order_consistency,
                "pointwise_structure_cards": [
                    {
                        "reference_idx": reference_idx,
                        "parsed_ok": card.parsed_ok,
                        "parsed": card.parsed,
                        "raw_response": card.raw_response,
                        "error": card.error,
                        "call": card.call,
                        "attempts": card.attempts,
                    }
                    for (card_fold, reference_idx), card in sorted(
                        pointwise_cards.items()
                    )
                    if card_fold == fold
                ],
                "crossfit_casebook": crossfit_casebooks.get(fold, []),
                "crossfit_casebook_nearest_label": casebook_nearest_labels.get(
                    fold
                ),
                "blind_conflict_adjudication": blind_conflict_adjudication_result,
                "no_llm_label": no_llm_label,
                "no_llm_confidence": no_llm_conf,
                "no_llm_pchembl_label": pchembl_label,
                "no_llm_pchembl_confidence": pchembl_conf,
                "no_llm_pchembl_estimate": pchembl_estimate,
                "reference_selection": prepared[fold].get(
                    "reference_selection"
                ),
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
                        "single_order_repeat_choices": [
                            (
                                single_order_choices[(fold, pair_id, repeat)].choice
                                if not panel_only and not no_pairs
                                else None
                            )
                            for repeat in range(repeats)
                        ],
                        "reverse_order_repeat_choices": [
                            (
                                reverse_choices[(fold, pair_id, repeat)].choice
                                if pair_order_ensemble and not panel_only and not no_pairs
                                else None
                            )
                            for repeat in range(repeats)
                        ],
                        "order_balanced_repeat_labels": [
                            (
                                choices[(fold, pair_id, repeat)].parsed.get("forward_class")
                                if pair_order_ensemble and choices[(fold, pair_id, repeat)].parsed.get("reference_identity_agrees")
                                else (
                                    choices[(fold, pair_id, repeat)].parsed.get("choice")
                                    if pair_order_ensemble
                                    else None
                                )
                            )
                            for repeat in range(repeats)
                        ],
                        "orientation_agreement": (
                            [
                                bool(
                                    choices[(fold, pair_id, repeat)].parsed.get(
                                        "reference_identity_agrees"
                                    )
                                )
                                for repeat in range(repeats)
                            ]
                            if pair_order_ensemble
                            else None
                        ),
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
                "support_review_label": (
                    support_review_result.label
                    if support_review_result is not None
                    else None
                ),
                "support_review_confidence": (
                    support_review_result.confidence
                    if support_review_result is not None
                    else None
                ),
                "support_review": (
                    final_to_dict(support_review_result)
                    if support_review_result is not None
                    else None
                ),
                "support_review_repeats": [
                    final_to_dict(result)
                    for result in support_review_repeats.get(fold, [])
                ],
                "support_review_aggregation": (
                    support_review_aggregation.get(fold)
                ),
                "support_review_context": support_review_context.get(fold),
                "conflict_review": (
                    final_to_dict(conflict_review_result)
                    if conflict_review_result is not None
                    else None
                ),
                "conflict_review_repeats": [
                    final_to_dict(result)
                    for result in conflict_review_repeats.get(fold, [])
                ],
                "conflict_review_aggregation": (
                    conflict_review_aggregation.get(fold)
                ),
                "conflict_review_context": conflict_review_context.get(fold),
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
                "view_adjudication_label": (
                    view_adjudication.label
                    if view_adjudication is not None
                    else None
                ),
                "view_adjudication_confidence": (
                    view_adjudication.confidence
                    if view_adjudication is not None
                    else None
                ),
                "view_adjudication": (
                    final_to_dict(view_adjudication)
                    if view_adjudication is not None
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
                "retrieval_audit": panel_retrieval_audit.get(fold),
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
    group_members: dict[str, list[int]] = {}
    for fold in range(n_test):
        group_members.setdefault(molecule_groups[fold], []).append(fold)
    expanded_rows = []
    for row in rows:
        for member in group_members[molecule_groups[row["fold"]]]:
            expanded = dict(row)
            expanded["fold"] = member
            expanded["sample_id"] = f"C{member + 1:02d}"
            expanded["true"] = records[member].label
            expanded_rows.append(expanded)
    return expanded_rows, call_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", type=int, default=None)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--n-pairs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--pair-order-ensemble",
        action="store_true",
        help=(
            "judge every same-assay reference pair in both A/B orientations; "
            "retain a pair vote only when both orders select the same reference class"
        ),
    )
    parser.add_argument(
        "--pointwise-structure-analysis",
        action="store_true",
        help=(
            "have the LLM analyze each selected query-reference structure "
            "without activity labels before the usual pairwise class judgment"
        ),
    )
    parser.add_argument(
        "--llm-select-reference-pairs",
        action="store_true",
        help=(
            "let the LLM select anonymous outer-training structural contrasts "
            "before assay labels and potency are shown to the pairwise judge"
        ),
    )
    parser.add_argument(
        "--pair-strategy",
        choices=("contrast", "contrast-disjoint", "contrast-dpp", "legacy", "query-balanced"),
        default="contrast",
    )
    parser.add_argument(
        "--pair-similarity-mode",
        choices=("morgan", "atom-pair", "molformer-cosine"),
        default="morgan",
        help="structure representation used to rank active/inactive comparison pairs",
    )
    parser.add_argument(
        "--panel-similarity-mode",
        choices=("morgan", "atom-pair", "molformer-cosine"),
        default="morgan",
        help="structure representation used to select class-balanced panel references",
    )
    parser.add_argument(
        "--molecule-structure-format",
        choices=("smiles", "graph-json"),
        default="smiles",
        help=(
            "molecular structure serialization shown to the pairwise LLM; "
            "graph-json uses an explicit atom/bond graph and preserves stereochemistry"
        ),
    )
    parser.add_argument(
        "--neutral-label-codes",
        action="store_true",
        help=(
            "replace active/inactive words in pairwise prompts with balanced "
            "Class X/Class Y codes to diagnose label-surface bias"
        ),
    )
    parser.add_argument(
        "--molformer-embeddings",
        type=Path,
        default=None,
        help="canonical-SMILES keyed frozen MoLFormer embedding NPZ for molformer-cosine retrieval",
    )
    parser.add_argument("--no-class-prior", action="store_true")
    parser.add_argument(
        "--blind-assay-identity",
        action="store_true",
        help=(
            "hide explicit dataset, target, assay, and series names in the "
            "prompt; currently defined only for CHEMBL1136170, and molecular "
            "structures may still reveal the target"
        ),
    )
    parser.add_argument("--no-structural-diff", action="store_true")
    parser.add_argument("--local-evidence", action="store_true")
    parser.add_argument(
        "--mms-series-evidence",
        action="store_true",
        help="show fold-local same-scaffold analogs aligned by R-group site",
    )
    parser.add_argument(
        "--assay-cliff-context",
        action="store_true",
        help="include two locally similar cross-class pairs from the same outer-training fold",
    )
    parser.add_argument(
        "--local-sar-landscape",
        action="store_true",
        help="show a query-local graph of same-assay training labels, potency gaps, and structural similarities",
    )
    parser.add_argument("--local-regression", action="store_true")
    parser.add_argument("--sidechain-evidence", action="store_true")
    parser.add_argument("--invariant-sidechain-neighbors", action="store_true")
    parser.add_argument("--sidechain-min-fragments", type=int, default=4)
    parser.add_argument("--local-analog-evidence", action="store_true")
    parser.add_argument("--stereo-transfer", action="store_true")
    parser.add_argument("--one-fragment-cliff", action="store_true")
    parser.add_argument("--stereo-gated-pair", action="store_true")
    parser.add_argument("--halogen-gated-view", action="store_true")
    parser.add_argument("--halogen-deletion-view", action="store_true")
    parser.add_argument(
        "--assay-mmp-contrast-card",
        action="store_true",
        help=(
            "annotate exact fold-local same-assay panel pairs that differ by "
            "one terminal halogen; the LLM still makes the final class decision"
        ),
    )
    parser.add_argument("--adjudicate-views", action="store_true")
    parser.add_argument(
        "--view-adjudication-repeats",
        type=int,
        default=3,
    )
    parser.add_argument("--stereo-context-view", action="store_true")
    parser.add_argument("--no-functional-groups", action="store_true")
    parser.add_argument("--no-bond-signature", action="store_true")
    parser.add_argument("--no-linker-type", action="store_true")
    parser.add_argument("--no-same-scaffold-table", action="store_true")
    parser.add_argument("--constitutional-isomers", action="store_true")
    parser.add_argument("--strict-constitutional-isomers", action="store_true")
    parser.add_argument("--retrieval-consistency", action="store_true")
    parser.add_argument(
        "--conflict-review",
        action="store_true",
        help="ask the LLM for a second-stage judgment when its panel conflicts with the retrieval vote",
    )
    parser.add_argument(
        "--blind-conflict-review",
        action="store_true",
        help="hide first-stage labels and aggregate retrieval direction from the second-stage LLM reviewer",
    )
    parser.add_argument(
        "--blind-review-repeats",
        type=int,
        default=1,
        help="independent blind LLM reviews per triggered molecule; a strict majority is required",
    )
    parser.add_argument(
        "--reuse-panel-run",
        type=Path,
        help="reuse audited panel judgments from a compatible completed run",
    )
    parser.add_argument("--assume-shared-series", action="store_true")
    parser.add_argument("--no-class-contrast-features", action="store_true")
    parser.add_argument("--functional-group-neighbors", action="store_true")
    parser.add_argument("--pharmacophore-neighbors", action="store_true")
    parser.add_argument(
        "--local-site-support",
        action="store_true",
        help=(
            "add exact-core R-group support coverage to the panel prompt; "
            "the LLM still makes the final class decision"
        ),
    )
    parser.add_argument(
        "--local-site-review",
        action="store_true",
        help=(
            "run a fresh LLM support-coverage review only when the panel "
            "predicts active without an exact active R-group match"
        ),
    )
    parser.add_argument(
        "--local-site-review-repeats",
        type=int,
        default=3,
        help="independent fresh reviews for each triggered support-coverage fold",
    )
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
    parser.add_argument(
        "--blind-conflict-adjudication",
        action="store_true",
        help=(
            "ask a fresh LLM reviewer to classify only when the pairwise LLM "
            "disagrees with the same-run similarity-only control; hide both outputs"
        ),
    )
    parser.add_argument(
        "--adjudicate-all",
        action="store_true",
        help="run a final LLM review for every query, including unanimous pair votes",
    )
    parser.add_argument(
        "--crossfit-error-casebook",
        action="store_true",
        help=(
            "give the final LLM same-assay inner-fold predictions paired with "
            "their measured outcomes"
        ),
    )
    parser.add_argument(
        "--casebook-cases-per-class",
        type=int,
        default=2,
        help="nearest inner-fold calibration examples retained per measured class",
    )
    parser.add_argument(
        "--retrieval-aware-adjudication",
        action="store_true",
        help=(
            "show same-fold, same-assay similarity-only evidence to the final LLM "
            "review; requires --adjudicate-all"
        ),
    )
    parser.add_argument("--no-randomize-sides", action="store_true")
    parser.add_argument("--panel", action="store_true")
    parser.add_argument("--panel-only", action="store_true")
    parser.add_argument("--panel-size", type=int, default=4)
    parser.add_argument("--auto-panel-size", action="store_true")
    parser.add_argument("--panel-repeats", type=int, default=1)
    parser.add_argument(
        "--strict-panel-vote-majority",
        action="store_true",
        help=(
            "aggregate panel labels only when active or inactive has a strict "
            "majority of all planned LLM votes; Uncertain votes count toward abstention"
        ),
    )
    parser.add_argument("--potency-view", action="store_true")
    parser.add_argument("--potency-size", type=int, default=8)
    parser.add_argument("--potency-only", action="store_true")
    parser.add_argument(
        "--local-analog-fallback",
        action="store_true",
        help="allow cautious nearest-measured-analog calls when no pair directly measures the change",
    )
    parser.add_argument(
        "--verified-measurements",
        type=Path,
        help="verify and use same-assay pChEMBL values from a source sidecar",
    )
    parser.add_argument("--force-panel-decision", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument(
        "--local-pair-similarity-floor",
        type=float,
        default=0.0,
        help="only construct measured matched pairs at or above this Tanimoto similarity",
    )
    parser.add_argument(
        "--pose-ensemble-evidence",
        type=Path,
        help=(
            "append label-blind, receptor-resolved PPARγ docking-pose evidence "
            "to pairwise prompts; currently supports CHEMBL1136170 only"
        ),
    )
    parser.add_argument(
        "--boundary-support-evidence",
        type=Path,
        help=(
            "append exact-assay, outer-training SVM support references to each "
            "pairwise prompt; the test prediction and margin are withheld"
        ),
    )
    parser.add_argument(
        "--boundary-support-panel",
        action="store_true",
        help=(
            "append the validated boundary-support references to the panel "
            "prompt as non-binding evidence; requires --boundary-support-evidence"
        ),
    )
    parser.add_argument(
        "--locality-panel",
        action="store_true",
        help="retrieve class-balanced references by query scaffold/sidechain locality",
    )
    parser.add_argument(
        "--boundary-potency-panel",
        action="store_true",
        help=(
            "rank class-balanced references by training-fold similarity and "
            "distance to the fixed assay cutoff; measurements are not exposed"
        ),
    )
    parser.add_argument(
        "--natural-neighborhood-panel",
        action="store_true",
        help=(
            "retrieve the globally nearest same-assay references without a "
            "per-class quota; the LLM sees the observed local label mix"
        ),
    )
    parser.add_argument(
        "--natural-neighborhood-size",
        type=int,
        default=4,
        help="total reference count for --natural-neighborhood-panel",
    )
    parser.add_argument(
        "--activity-weighted-retrieval",
        action="store_true",
        help="rank panel references by Morgan Tanimoto weighted from outer-training labels only",
    )
    parser.add_argument(
        "--activity-weighted-morgan-radius",
        type=int,
        choices=(1, 2),
        default=2,
        help="Morgan radius for activity-weighted panel retrieval (1=ECFP2, 2=ECFP4)",
    )
    parser.add_argument(
        "--panel-mmr-relevance-weight",
        type=float,
        default=None,
        help=(
            "diversify each class-balanced panel with MMR; values near 1 favor "
            "query relevance, and values near 0 favor structural diversity"
        ),
    )
    parser.add_argument("--consensus", action="store_true")
    parser.add_argument("--stereo-view", action="store_true")
    parser.add_argument(
        "--matched-potency-view",
        action="store_true",
        help="use measured labels only to construct local matched pairs",
    )
    parser.add_argument("--stereo-limit", type=int, default=3)
    parser.add_argument("--no-pairs", action="store_true")
    parser.add_argument("--nearest-view", action="store_true")
    parser.add_argument("--nearest-size", type=int, default=6)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--extra-refs", action="store_true")
    parser.add_argument("--extra-context-refs", action="store_true")
    parser.add_argument("--auto-extra-refs", action="store_true")
    parser.add_argument("--gate-extra-refs", action="store_true")
    parser.add_argument("--extra-ref-min-similarity", type=float, default=0.7)
    parser.add_argument(
        "--verified-extra-refs",
        action="store_true",
        help="use only source-traceable same-assay references",
    )
    parser.add_argument(
        "--verified-extra-cutoff",
        type=float,
        default=7.0,
        help="documented pChEMBL cutoff for verified same-assay references",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--context-file", type=Path, default=ROOT / "data/improvement/task_catalog_context.json")
    args = parser.parse_args()
    if args.blind_assay_identity and set(args.datasets or ()) != {"CHEMBL1136170"}:
        parser.error(
            "--blind-assay-identity currently requires --datasets CHEMBL1136170"
        )
    if (
        args.pair_similarity_mode == "molformer-cosine"
        or args.panel_similarity_mode == "molformer-cosine"
    ):
        if not args.molformer_embeddings:
            parser.error(
                "molformer-cosine retrieval or panel selection requires "
                "--molformer-embeddings."
            )
        if (
            args.pair_similarity_mode == "molformer-cosine"
            and args.pair_strategy != "query-balanced"
        ):
            parser.error(
                "molformer-cosine retrieval requires --pair-strategy query-balanced."
            )
        if args.extra_refs or args.verified_extra_refs or args.auto_extra_refs:
            parser.error(
                "molformer-cosine retrieval pilot uses only the original same-assay records."
            )
    elif args.molformer_embeddings:
        parser.error(
            "--molformer-embeddings is only used by molformer-cosine retrieval "
            "or panel selection."
        )

    if args.boundary_support_evidence and not args.boundary_support_panel and (
        args.neutral_label_codes
        or args.verified_extra_refs
        or args.extra_context_refs
        or args.auxiliary
        or args.local_evidence
        or args.assay_cliff_context
        or args.local_sar_landscape
        or args.mms_series_evidence
        or args.local_regression
        or args.sidechain_evidence
        or args.invariant_sidechain_neighbors
        or args.local_analog_evidence
        or args.stereo_transfer
        or args.one_fragment_cliff
        or args.stereo_gated_pair
        or args.halogen_gated_view
        or args.halogen_deletion_view
        or args.adjudicate_views
        or args.stereo_context_view
        or args.constitutional_isomers
        or args.strict_constitutional_isomers
        or args.retrieval_consistency
        or args.functional_group_neighbors
        or args.pharmacophore_neighbors
        or args.functional_gate
        or args.topology
        or args.key_pairs
        or args.activity_weighted_retrieval
        or args.locality_panel
        or args.natural_neighborhood_panel
        or args.panel_mmr_relevance_weight is not None
        or args.matched_potency_view
        or args.pose_ensemble_evidence
        or args.panel
        or args.panel_only
        or args.adjudicate
        or args.adjudicate_all
        or args.crossfit_error_casebook
        or args.pointwise_structure_analysis
        or args.llm_select_reference_pairs
        or args.potency_view
        or args.potency_only
        or args.consensus
        or args.stereo_view
        or args.nearest_view
        or args.no_pairs
    ):
        parser.error(
            "--boundary-support-evidence is isolated to the plain pairwise LLM "
            "profile with same-assay task molecules only."
        )

    if args.pointwise_structure_analysis and (args.no_pairs or args.panel_only):
        parser.error(
            "--pointwise-structure-analysis requires pairwise reference judgments"
        )
    if args.llm_select_reference_pairs and (args.no_pairs or args.panel_only):
        parser.error(
            "--llm-select-reference-pairs requires pairwise reference judgments"
        )

    if args.extra_refs or args.auto_extra_refs:
        parser.error(
            "--extra-refs and --auto-extra-refs are disabled; use "
            "--verified-extra-refs for source-traceable same-assay records."
        )
    if args.extra_context_refs and not args.verified_extra_refs:
        parser.error("--extra-context-refs requires --verified-extra-refs.")
    if args.gate_extra_refs and not args.verified_extra_refs:
        parser.error("--gate-extra-refs requires --verified-extra-refs.")
    if sum((args.activity_weighted_retrieval, args.locality_panel, args.natural_neighborhood_panel, args.boundary_potency_panel)) > 1:
        parser.error(
            "Choose only one of --activity-weighted-retrieval, --locality-panel, "
            "--natural-neighborhood-panel, or --boundary-potency-panel."
        )
    if args.locality_panel and args.panel_mmr_relevance_weight is not None:
        parser.error("--locality-panel and --panel-mmr-relevance-weight are separate retrieval methods.")
    if args.natural_neighborhood_size < 1:
        parser.error("--natural-neighborhood-size must be at least 1.")
    if args.natural_neighborhood_size != 4 and not args.natural_neighborhood_panel:
        parser.error("--natural-neighborhood-size requires --natural-neighborhood-panel.")
    if args.natural_neighborhood_panel and not (args.panel or args.panel_only):
        parser.error("--natural-neighborhood-panel requires --panel or --panel-only.")
    if args.boundary_potency_panel and not (args.panel or args.panel_only):
        parser.error("--boundary-potency-panel requires --panel or --panel-only.")
    if args.assay_mmp_contrast_card and not (args.panel or args.panel_only):
        parser.error("--assay-mmp-contrast-card requires --panel or --panel-only.")
    if args.activity_weighted_retrieval and not (args.panel or args.panel_only):
        parser.error("--activity-weighted-retrieval requires --panel or --panel-only.")
    if args.activity_weighted_morgan_radius != 2 and not args.activity_weighted_retrieval:
        parser.error(
            "--activity-weighted-morgan-radius requires --activity-weighted-retrieval."
        )
    if args.panel_mmr_relevance_weight is not None:
        if not 0.0 < args.panel_mmr_relevance_weight <= 1.0:
            parser.error("--panel-mmr-relevance-weight must be in (0, 1].")
        if not args.activity_weighted_retrieval:
            parser.error("--panel-mmr-relevance-weight requires --activity-weighted-retrieval.")
    if (
        args.panel_similarity_mode != "morgan"
        and args.activity_weighted_retrieval
    ):
        parser.error(
            "non-Morgan --panel-similarity-mode cannot be combined with "
            "--activity-weighted-retrieval."
        )
    if args.conflict_review and not args.panel_only:
        parser.error("--conflict-review requires --panel-only.")
    if args.blind_conflict_review and not args.conflict_review:
        parser.error("--blind-conflict-review requires --conflict-review.")
    if args.blind_conflict_review and not args.reuse_panel_run:
        parser.error("--blind-conflict-review requires --reuse-panel-run.")
    if args.blind_review_repeats < 1:
        parser.error("--blind-review-repeats must be at least 1.")
    if args.casebook_cases_per_class < 1:
        parser.error("--casebook-cases-per-class must be at least 1.")
    if args.blind_review_repeats != 1 and not args.blind_conflict_review:
        parser.error(
            "--blind-review-repeats greater than 1 requires --blind-conflict-review."
        )
    if args.blind_conflict_adjudication and (
        args.adjudicate
        or args.adjudicate_all
        or args.crossfit_error_casebook
        or args.panel
        or args.panel_only
        or args.potency_view
        or args.potency_only
        or args.consensus
        or args.stereo_view
        or args.stereo_gated_pair
        or args.halogen_gated_view
        or args.halogen_deletion_view
        or args.stereo_context_view
        or args.nearest_view
        or args.no_pairs
        or args.conflict_review
    ):
        parser.error(
            "--blind-conflict-adjudication requires the plain pairwise profile "
            "without another review or auxiliary classifier view."
        )
    if args.retrieval_aware_adjudication and not args.adjudicate_all:
        parser.error("--retrieval-aware-adjudication requires --adjudicate-all.")
    if args.crossfit_error_casebook and (
        args.panel_only or args.no_pairs or args.potency_only
    ):
        parser.error(
            "--crossfit-error-casebook requires the pairwise LLM classifier."
        )
    if args.local_site_review and not (args.panel or args.panel_only):
        parser.error("--local-site-review requires --panel or --panel-only.")
    if args.local_site_review_repeats < 1:
        parser.error("--local-site-review-repeats must be at least 1.")

    args.context_file = args.context_file.resolve()
    args.molformer_embeddings = (
        args.molformer_embeddings.resolve()
        if args.molformer_embeddings
        else None
    )
    args.reuse_panel_run = (
        args.reuse_panel_run.resolve() if args.reuse_panel_run else None
    )
    args.boundary_support_evidence = (
        args.boundary_support_evidence.resolve()
        if args.boundary_support_evidence
        else None
    )
    args.verified_measurements = (
        args.verified_measurements.resolve()
        if args.verified_measurements
        else None
    )
    if args.verified_measurements and not (
        args.potency_view or args.matched_potency_view
    ):
        parser.error(
            "--verified-measurements requires --potency-view or "
            "--matched-potency-view."
        )
    if args.matched_potency_view and not args.local_only:
        parser.error("--matched-potency-view requires --local-only.")
    if args.local_analog_fallback and not args.matched_potency_view:
        parser.error("--local-analog-fallback requires --matched-potency-view.")
    if args.verified_measurements and not args.context_file.is_file():
        parser.error(
            "--verified-measurements requires a context file with the task's "
            "documented label cutoff."
        )
    if (
        args.reuse_panel_run
        and not args.conflict_review
        and not args.blind_conflict_review
        and not args.local_site_review
        and not args.strict_panel_vote_majority
    ):
        parser.error(
            "--reuse-panel-run requires a review stage or "
            "--strict-panel-vote-majority for aggregation-only evaluation."
        )
    if args.reuse_panel_run and not args.panel_only:
        parser.error("--reuse-panel-run requires --panel-only.")
    if args.reuse_panel_run and args.output.resolve() == args.reuse_panel_run:
        parser.error("--output must differ from --reuse-panel-run.")
    if args.reuse_panel_run:
        try:
            validate_reusable_panel_run(
                args.reuse_panel_run,
                args,
                hashlib.sha256(args.context_file.read_bytes()).hexdigest(),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"cannot reuse panel run: {exc}")
    logging.basicConfig(level=logging.WARNING)
    started = time.time()
    manifest = json.loads(args.manifest.read_text())
    measurements = json.loads(MEASUREMENTS.read_text())
    wanted = set(args.datasets or [item["dataset"] for item in manifest])
    pose_ensemble_evidence = None
    pose_ensemble_evidence_audit = None
    if args.pose_ensemble_evidence:
        if wanted != {"CHEMBL1136170"}:
            parser.error("--pose-ensemble-evidence currently requires only CHEMBL1136170")
        pose_ensemble_evidence = json.loads(
            args.pose_ensemble_evidence.read_text(encoding="utf-8")
        )
        if (
            pose_ensemble_evidence.get("schema")
            != "molactagent.pparg_pose_mode_evidence.v1"
            or pose_ensemble_evidence.get("activity_labels_used") is not False
        ):
            parser.error("Pose-ensemble evidence schema/provenance check failed.")
        pose_ensemble_evidence_audit = {
            "path": str(args.pose_ensemble_evidence),
            "sha256": hashlib.sha256(
                args.pose_ensemble_evidence.read_bytes()
            ).hexdigest(),
            "schema": pose_ensemble_evidence["schema"],
            "activity_labels_used": False,
            "molecules": len(pose_ensemble_evidence.get("molecules", {})),
        }
    boundary_support_raw = None
    boundary_support_evidence_audit = None
    if args.boundary_support_evidence:
        if wanted != {"CHEMBL1136170"}:
            parser.error(
                "--boundary-support-evidence currently requires only CHEMBL1136170"
            )
        if args.pose_ensemble_evidence:
            parser.error(
                "Boundary-support evidence must be evaluated as the sole new evidence source."
            )
    if args.boundary_support_panel and not args.boundary_support_evidence:
        parser.error("--boundary-support-panel requires --boundary-support-evidence.")
    if args.boundary_support_panel and not (args.panel or args.panel_only):
        parser.error("--boundary-support-panel requires --panel or --panel-only.")
        boundary_support_raw = json.loads(
            args.boundary_support_evidence.read_text(encoding="utf-8")
        )
        boundary_support_evidence_audit = {
            "path": str(args.boundary_support_evidence),
            "sha256": hashlib.sha256(
                args.boundary_support_evidence.read_bytes()
            ).hexdigest(),
            "assay": boundary_support_raw.get("assay"),
            "external_reference_count": boundary_support_raw.get(
                "external_reference_count"
            ),
            "rows": len(boundary_support_raw.get("rows", [])),
            "model_predictions_or_margins_sent_to_llm": False,
        }
    if args.context_file != ROOT / "data/improvement/task_catalog_context.json":
        context_overrides = json.loads(args.context_file.read_text(encoding="utf-8"))
        for dataset, context in context_overrides.items():
            TASK_CONTEXT[dataset] = {
                "endpoint": str(context["endpoint"]),
                "series": str(context["series"]),
            }
        if args.verified_measurements:
            missing = wanted - set(context_overrides)
            if missing:
                raise ValueError(
                    "Verified measurements require frozen context for every dataset: "
                    + ", ".join(sorted(missing))
                )
            for dataset in wanted:
                provenance = context_overrides[dataset].get("provenance", {})
                cutoff = provenance.get("label_cutoff")
                if cutoff is None:
                    raise ValueError(f"Frozen context lacks label cutoff for {dataset}")
                LABEL_CUTOFFS[dataset] = float(cutoff)
    verified_measurement_values = {}
    verified_measurement_audit = None
    if args.verified_measurements:
        sidecar = json.loads(args.verified_measurements.read_text())
        if not wanted <= set(sidecar):
            raise ValueError(
                "Verified measurement sidecar does not cover every selected dataset."
            )
        development_manifest = {
            item["dataset"]: item
            for item in json.loads(DEVELOPMENT_MANIFEST.read_text())
        }
        for dataset in sorted(wanted):
            item = development_manifest.get(dataset)
            if item is None:
                raise ValueError(
                    f"Verified measurements currently require a development-catalog task: {dataset}"
                )
            frame = pd.read_csv(ROOT / item["path"])
            verified_measurement_values[dataset] = verify_sidecar(
                ROOT,
                dataset,
                frame,
                sidecar[dataset],
            )
        verified_measurement_audit = {
            "sidecar_path": str(args.verified_measurements),
            "sidecar_sha256": hashlib.sha256(
                args.verified_measurements.read_bytes()
            ).hexdigest(),
            "datasets": sorted(wanted),
            "verified_rows": {
                dataset: len(values)
                for dataset, values in verified_measurement_values.items()
            },
        }
    molformer_embedding_by_canonical = None
    molformer_embedding_audit = None
    if args.molformer_embeddings:
        if not args.molformer_embeddings.is_file():
            raise FileNotFoundError(args.molformer_embeddings)
        with np.load(args.molformer_embeddings, allow_pickle=False) as payload:
            if not {"canonical_smiles", "embeddings"} <= set(payload.files):
                raise ValueError(
                    "MoLFormer NPZ must contain canonical_smiles and embeddings arrays."
                )
            canonical_smiles = [str(value) for value in payload["canonical_smiles"]]
            embedding_matrix = np.asarray(payload["embeddings"], dtype=float)
        if (
            embedding_matrix.ndim != 2
            or embedding_matrix.shape[0] != len(canonical_smiles)
            or len(set(canonical_smiles)) != len(canonical_smiles)
            or not np.isfinite(embedding_matrix).all()
        ):
            raise ValueError("Invalid or duplicate MoLFormer embedding records.")
        molformer_embedding_by_canonical = {
            smiles: embedding_matrix[index]
            for index, smiles in enumerate(canonical_smiles)
        }
        embedding_summary_path = args.molformer_embeddings.with_name("summary.json")
        embedding_summary = (
            json.loads(embedding_summary_path.read_text())
            if embedding_summary_path.is_file()
            else {}
        )
        molformer_embedding_audit = {
            "file": str(args.molformer_embeddings),
            "sha256": hashlib.sha256(
                args.molformer_embeddings.read_bytes()
            ).hexdigest(),
            "molecule_count": len(canonical_smiles),
            "embedding_dimension": int(embedding_matrix.shape[1]),
            "model_id": embedding_summary.get("model_id"),
            "model_revision": embedding_summary.get("model_revision"),
            "role": "frozen unlabeled structure representation for retrieval only",
        }
    wanted = set(args.datasets or [item["dataset"] for item in manifest])
    source_paths = [
        Path(__file__), HERE / "pairwise_llm.py", HERE / "reference_llm.py",
        HERE / "run_reference_llm.py", HERE / "auxiliary_measurements.py",
        HERE / "pparg_pose_mode_evidence.py",
        *sorted((ROOT / "molactagent").rglob("*.py")),
    ]
    source_fingerprint = hashlib.sha256(
        b"".join(hashlib.sha256(path.read_bytes()).digest() for path in source_paths)
        + (
            args.molformer_embeddings.read_bytes()
            if args.molformer_embeddings
            else b""
        )
        + (
            args.boundary_support_evidence.read_bytes()
            if args.boundary_support_evidence
            else b""
        )
        + json.dumps(
            {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
             "rdkit": rdkit.__version__, "scikit_learn": sklearn.__version__,
             "settings": {key: value for key, value in vars(args).items()
                          if key not in {"resume", "output"}}},
            sort_keys=True, default=str,
        ).encode("utf-8")
    ).hexdigest()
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
        pair_similarity_mode=args.pair_similarity_mode,
        include_class_prior=not args.no_class_prior,
        blind_assay_identity=args.blind_assay_identity,
        include_structural_differences=not args.no_structural_diff,
        include_local_evidence=args.local_evidence,
        include_assay_cliff_context=args.assay_cliff_context,
        include_local_sar_landscape=args.local_sar_landscape,
        include_mms_series_evidence=args.mms_series_evidence,
        include_local_regression=args.local_regression,
        include_sidechain_evidence=args.sidechain_evidence,
        invariant_sidechain_neighbors=args.invariant_sidechain_neighbors,
        sidechain_min_fragments=args.sidechain_min_fragments,
        include_local_analogs=args.local_analog_evidence,
        allow_local_analog_fallback=args.local_analog_fallback,
        include_stereo_transfer=args.stereo_transfer,
        include_one_fragment_cliff=args.one_fragment_cliff,
        include_assay_mmp_contrast_card=args.assay_mmp_contrast_card,
        include_functional_groups=not args.no_functional_groups,
        include_bond_signature=not args.no_bond_signature,
        functional_gate=args.functional_gate,
        functional_max_support=args.functional_max_support,
        include_linker_type=not args.no_linker_type,
        include_same_scaffold_table=not args.no_same_scaffold_table,
        include_constitutional_isomers=args.constitutional_isomers,
        strict_constitutional_isomers=args.strict_constitutional_isomers,
        include_retrieval_consistency=args.retrieval_consistency,
        assume_shared_series=args.assume_shared_series,
        include_class_contrast_features=not args.no_class_contrast_features,
        include_functional_group_neighbors=args.functional_group_neighbors,
        include_pharmacophore_neighbors=args.pharmacophore_neighbors,
        include_local_site_support=args.local_site_support,
        include_key_pairs=args.key_pairs,
        include_topology=args.topology,
        local_pair_similarity_floor=args.local_pair_similarity_floor,
        include_auxiliary=args.auxiliary,
        molecule_structure_format=args.molecule_structure_format,
        neutral_label_codes=args.neutral_label_codes,
    )
    preflight = llm.ping(timeout=30.0)
    if not preflight.get("ok"):
        raise RuntimeError(f"LLM preflight failed: {preflight}")
    print(f"preflight: {preflight}", flush=True)

    all_rows = []
    all_calls = []
    completed = set()
    auxiliary_assays_used = {}
    extra_filter_counts = {}
    for item in manifest:
        dataset = item["dataset"]
        if dataset not in wanted:
            continue
        rows_path = args.output / f"{dataset}.json"
        calls_path = args.output / f"{dataset}.calls.json"
        panel_checkpoint_dir = args.output / ".panel-checkpoints" / dataset
        if args.resume and rows_path.exists() and not panel_checkpoint_dir.exists():
            rows = json.loads(rows_path.read_text())
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"Invalid resume checkpoint: {rows_path}")
            calls = (
                json.loads(calls_path.read_text())
                if calls_path.exists()
                else []
            )
            all_rows.extend(rows)
            all_calls.extend(calls)
            completed.add(dataset)
            print(
                f"{dataset}: resumed {len(rows)} saved predictions",
                flush=True,
            )
            continue
        reuse_panel_rows = None
        if args.reuse_panel_run:
            reused_path = args.reuse_panel_run / f"{dataset}.json"
            if not reused_path.is_file():
                raise FileNotFoundError(
                    f"Reusable panel run lacks task results: {reused_path}"
                )
            reuse_panel_rows = json.loads(reused_path.read_text(encoding="utf-8"))
        frame = pd.read_csv(ROOT / item["path"])
        measured = measurements.get(dataset, {}).get("rows", [])
        auxiliary = load_auxiliary(dataset) if args.auxiliary else {}
        auxiliary_assays_used[dataset] = AUX_ASSAYS.get(dataset, {})
        pchembl_map = {
            row["canonical_smiles"]: row["pchembl_value"]
            for row in measured
            if row.get("pchembl_value") is not None
        }
        if dataset in verified_measurement_values:
            pchembl_map = verified_measurement_values[dataset]
        records = ReferenceLLMClassifier.records_from_frame(
            frame,
            pchembl_by_canonical=pchembl_map,
            auxiliary_by_canonical=auxiliary,
            retrieval_morgan_radius=args.activity_weighted_morgan_radius,
        )
        if molformer_embedding_by_canonical is not None:
            record_canonicals = {record.canonical for record in records}
            embedding_canonicals = set(molformer_embedding_by_canonical)
            if record_canonicals != embedding_canonicals:
                missing = sorted(record_canonicals - embedding_canonicals)
                extra = sorted(embedding_canonicals - record_canonicals)
                raise ValueError(
                    "MoLFormer embedding structures do not exactly match the "
                    f"same-assay task records; missing={missing[:3]}, extra={extra[:3]}"
                )
            for record in records:
                record.retrieval_embedding = molformer_embedding_by_canonical[
                    record.canonical
                ]
        n_test = int(item.get("n", len(frame)))
        boundary_support_rows = None
        if boundary_support_raw is not None:
            boundary_support_rows = validate_boundary_support_evidence(
                dataset,
                records,
                n_test=n_test,
                evidence=boundary_support_raw,
            )
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(
                args.output / "boundary_support_evidence.json",
                boundary_support_raw,
            )
        extra_path = EXTRA / f"{dataset}_extra.csv"
        extra_records = []
        if (
            args.verified_extra_refs
            and extra_path.exists()
        ):
            extra_frame = pd.read_csv(extra_path)
            extra_source_count = len(extra_frame)
            original_constitutions = {
                Chem.MolToSmiles(record.mol, isomericSmiles=False)
                for record in records
            }
            document_path = DOCUMENTS / f"{dataset}_activities.json"
            if not document_path.is_file():
                raise ValueError(
                    f"Verified extras require a complete source snapshot for {dataset}."
                )
            valid, audit = eligible_same_assay_references(
                extra_frame,
                measurements.get(dataset, {}),
                document_path,
                cutoff=args.verified_extra_cutoff,
                original_constitutions=original_constitutions,
                candidate_path=extra_path,
            )
            extra_measured = {
                row["canonical_smiles"]: row["pchembl_value"]
                for _, row in valid.iterrows()
                if pd.notna(row.get("pchembl_value"))
            }
            extra_records = ReferenceLLMClassifier.records_from_frame(
                valid,
                smiles_col="canonical_smiles",
                label_col="class_label",
                pchembl_by_canonical=extra_measured,
                auxiliary_by_canonical=auxiliary,
                retrieval_morgan_radius=args.activity_weighted_morgan_radius,
            )
            extra_filter_counts[dataset] = {
                "raw": extra_source_count,
                "retained": len(extra_records),
                "auto_used": bool(extra_records),
                **audit,
            }
        else:
            extra_filter_counts[dataset] = {
                "raw": 0,
                "original_constitution_overlap": 0,
                "retained": 0,
                "auto_used": False,
                "policy": "original-task references only",
            }
        if args.verified_extra_refs:
            records = records + extra_records
        molecule_groups = [
            Chem.MolToSmiles(record.mol, isomericSmiles=True)
            for record in records
        ]
        context_records = (
            records + extra_records
                if args.extra_context_refs and not args.verified_extra_refs
            else records
        )
        n_test_groups = len(set(molecule_groups[:n_test]))
        task_panel_size = (
            4
            if args.auto_panel_size and n_test_groups <= 7
            else args.panel_size
        )
        rows, calls = evaluate_task(
            dataset,
            records,
            molecule_groups,
            judge,
            context_records=context_records,
            n_test=n_test,
            repeats=args.repeats,
            max_workers=args.max_workers,
            smoke=args.smoke,
            selected_folds=args.folds,
            adjudicate=(
                args.adjudicate
                or args.adjudicate_all
                or args.crossfit_error_casebook
            ),
            adjudicate_all=(args.adjudicate_all or args.crossfit_error_casebook),
            randomize_sides=not args.no_randomize_sides,
            pair_order_ensemble=args.pair_order_ensemble,
            pointwise_structure_analysis=args.pointwise_structure_analysis,
            llm_select_reference_pairs=args.llm_select_reference_pairs,
            panel=args.panel,
            panel_only=args.panel_only,
            panel_size=task_panel_size,
            panel_repeats=args.panel_repeats,
            panel_similarity_mode=args.panel_similarity_mode,
            assay_mmp_contrast_card=args.assay_mmp_contrast_card,
            strict_panel_vote_majority=args.strict_panel_vote_majority,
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
            adjudicate_views=args.adjudicate_views,
            view_adjudication_repeats=args.view_adjudication_repeats,
            stereo_context_view=args.stereo_context_view,
            nearest_view=args.nearest_view,
            nearest_size=args.nearest_size,
            n_original=n_test,
            locality_panel=args.locality_panel,
            natural_neighborhood_panel=args.natural_neighborhood_panel,
            boundary_potency_panel=args.boundary_potency_panel,
            natural_neighborhood_size=args.natural_neighborhood_size,
            activity_weighted_retrieval=args.activity_weighted_retrieval,
            activity_weighted_morgan_radius=args.activity_weighted_morgan_radius,
            panel_mmr_relevance_weight=args.panel_mmr_relevance_weight,
            conflict_review=args.conflict_review,
            blind_conflict_review=args.blind_conflict_review,
            blind_review_repeats=args.blind_review_repeats,
            blind_conflict_adjudication=args.blind_conflict_adjudication,
            retrieval_aware_adjudication=args.retrieval_aware_adjudication,
            reuse_panel_rows=reuse_panel_rows,
            pose_ensemble_evidence=pose_ensemble_evidence,
            crossfit_error_casebook=args.crossfit_error_casebook,
            casebook_cases_per_class=args.casebook_cases_per_class,
            gate_extra_refs=args.gate_extra_refs,
            extra_ref_min_similarity=args.extra_ref_min_similarity,
            panel_checkpoint_dir=panel_checkpoint_dir,
            resume_panel=args.resume,
            source_fingerprint=source_fingerprint,
            boundary_support_evidence=boundary_support_rows,
            boundary_support_panel=args.boundary_support_panel,
            local_site_review=args.local_site_review,
            local_site_review_repeats=args.local_site_review_repeats,
        )
        all_rows.extend(rows)
        all_calls.extend(calls)
        write_json(rows_path, rows)
        write_json(calls_path, calls)
        completed.add(dataset)

    missing = wanted - completed
    if missing:
        raise ValueError(
            "Selected datasets were not present in the manifest: "
            + ", ".join(sorted(missing))
        )

    predictions = pd.DataFrame(
        [
            {
                "dataset": row["dataset"],
                "fold": row["fold"],
                "sample_id": row["sample_id"],
                "true": row["true"],
                "llm_label": row["llm_label"],
                "llm_confidence": row["llm_confidence"],
                "pairwise_base_label": row["pairwise_base_label"],
                "reference_selection_status": (
                    "not_used"
                    if row.get("reference_selection") is None
                    else (
                        "parsed"
                        if row["reference_selection"].get("parsed_ok")
                        else "failed"
                    )
                ),
                "selected_reference_pair_ids": json.dumps(
                    (row.get("reference_selection") or {}).get(
                        "selected_pair_ids", []
                    )
                ),
                "pairwise_vote_label": row.get("pairwise_vote_label"),
                "pairwise_vote_confidence": row.get(
                    "pairwise_vote_confidence"
                ),
                "crossfit_casebook_nearest_label": row.get(
                    "crossfit_casebook_nearest_label"
                ),
                "crossfit_casebook_eligible_count": sum(
                    case.get("eligible_for_prompt", False)
                    for case in row.get("crossfit_casebook", [])
                ),
                "blind_conflict_adjudication_label": (
                    (row.get("blind_conflict_adjudication") or {}).get("label")
                ),
                "blind_conflict_adjudication_status": (
                    "not_triggered"
                    if row.get("blind_conflict_adjudication") is None
                    else (
                        "parsed"
                        if row["blind_conflict_adjudication"].get("parsed_ok")
                        else "failed"
                    )
                ),
                "no_llm_label": row["no_llm_label"],
                "no_llm_confidence": row["no_llm_confidence"],
                "no_llm_pchembl_label": row["no_llm_pchembl_label"],
                "no_llm_pchembl_confidence": row["no_llm_pchembl_confidence"],
                "panel_label": row.get("panel_label"),
                "panel_confidence": row.get("panel_confidence"),
                "conflict_review_label": (
                    (row.get("conflict_review") or {}).get("label")
                ),
                "conflict_review_confidence": (
                    (row.get("conflict_review") or {}).get("confidence")
                ),
                "conflict_review_repeat_labels": json.dumps(
                    [
                        result.get("label")
                        for result in row.get("conflict_review_repeats", [])
                    ]
                ),
                "conflict_review_aggregation": json.dumps(
                    row.get("conflict_review_aggregation")
                ),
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
                "view_adjudication_label": row.get(
                    "view_adjudication_label"
                ),
                "view_adjudication_confidence": row.get(
                    "view_adjudication_confidence"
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
                "pairwise_single_order_label": row.get(
                    "pairwise_single_order_label"
                ),
                "pairwise_single_order_confidence": row.get(
                    "pairwise_single_order_confidence"
                ),
                "pair_order_consistency": row.get("pair_order_consistency"),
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
            ("pairwise_single_order_llm", "pairwise_single_order_label"),
            ("pairwise_vote_without_crossfit_casebook", "pairwise_vote_label"),
            ("pairwise_llm_before_blind_conflict_review", "pairwise_base_label"),
            (
                "crossfit_casebook_nearest_no_llm",
                "crossfit_casebook_nearest_label",
            ),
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
    recorded_attempts = [
        attempt["call"]
        for vote in all_calls
        if vote.get("stage") in {
            "panel", "conflict_review", "blind_conflict_adjudication"
        }
        for attempt in vote.get("attempts", [])
        if attempt.get("call")
    ]
    context_path = args.context_file
    context_sha256 = (
        hashlib.sha256(context_path.read_bytes()).hexdigest()
        if context_path.exists()
        else None
    )
    write_json(
        args.output / "summary.json",
        {
            "status": "complete",
            "route": {**ROUTE, "api_key": "<configured>"},
            "preflight": preflight,
            "verified_measurements": verified_measurement_audit,
            "retrieval_embedding": molformer_embedding_audit,
            "pose_ensemble_evidence": pose_ensemble_evidence_audit,
            "boundary_support_evidence": boundary_support_evidence_audit,
            "task_context_file": str(context_path),
            "task_context_sha256": context_sha256,
            "task_context": {
                dataset: TASK_CONTEXT.get(
                    dataset,
                    {
                        "endpoint": "Binary activity classification.",
                        "series": "",
                    },
                )
                for dataset in sorted(completed)
            },
            "label_cutoffs": {
                dataset: LABEL_CUTOFFS.get(dataset, 7.0)
                for dataset in sorted(completed)
            },
            "settings": {
                "outer": "leave-one-canonical-molecule-group-out",
                "n_pairs": args.n_pairs,
                "repeats": args.repeats,
                "pair_order_ensemble": args.pair_order_ensemble,
                "pointwise_structure_analysis": args.pointwise_structure_analysis,
                "llm_select_reference_pairs": args.llm_select_reference_pairs,
                "reference_candidate_pool_multiplier": (
                    4 if args.llm_select_reference_pairs else None
                ),
                "reference_selection_inputs": (
                    "outer-training-fold molecular structures and structure-only descriptors; candidate contrasts are constructed from training labels, but label direction, potency, query outcome, and explicit assay identity are withheld"
                    if args.llm_select_reference_pairs
                    else None
                ),
                "pair_order_aggregation": (
                    "strict measured-reference-class agreement across both A/B orientations; otherwise pair is uncertain"
                    if args.pair_order_ensemble
                    else None
                ),
                "temperature": 0.0,
                "max_tokens": ROUTE["max_tokens"],
                "response_format": not args.no_response_format,
                "max_workers": args.max_workers,
                "extra_refs": args.extra_refs,
                "verified_extra_refs": args.verified_extra_refs,
                "verified_extra_cutoff": args.verified_extra_cutoff,
                "extra_context_refs": args.extra_context_refs,
                "auto_extra_refs": args.auto_extra_refs,
                "gate_extra_refs": args.gate_extra_refs,
                "extra_ref_min_similarity": args.extra_ref_min_similarity,
                "pair_strategy": args.pair_strategy,
                "pair_similarity_mode": args.pair_similarity_mode,
                "panel_similarity_mode": args.panel_similarity_mode,
                "molecule_structure_format": args.molecule_structure_format,
                "neutral_label_codes": args.neutral_label_codes,
                "neutral_label_code_mapping": (
                    "active/inactive to Class X/Class Y, reversed on odd query indices"
                    if args.neutral_label_codes
                    else None
                ),
                "blind_assay_identity": args.blind_assay_identity,
                "pose_ensemble_evidence": bool(args.pose_ensemble_evidence),
                "boundary_support_evidence": bool(args.boundary_support_evidence),
                "boundary_support_panel": bool(args.boundary_support_panel),
                "boundary_support_selection": (
                    "one influential outer-training SVM support vector per measured class; test prediction, margin, signed contributions, and class vote withheld"
                    if args.boundary_support_evidence
                    else None
                ),
                "boundary_support_sidecar": (
                    str(args.boundary_support_evidence)
                    if args.boundary_support_evidence
                    else None
                ),
                "class_prior": not args.no_class_prior,
                "structural_differences": not args.no_structural_diff,
                "local_evidence": args.local_evidence,
                "assay_cliff_context": args.assay_cliff_context,
                "local_sar_landscape": args.local_sar_landscape,
                "mms_series_evidence": args.mms_series_evidence,
                "local_regression": args.local_regression,
                "sidechain_evidence": args.sidechain_evidence,
                "invariant_sidechain_neighbors": args.invariant_sidechain_neighbors,
                "sidechain_min_fragments": args.sidechain_min_fragments,
                "local_analog_evidence": args.local_analog_evidence,
                "stereo_transfer": args.stereo_transfer,
                "one_fragment_cliff": args.one_fragment_cliff,
                "stereo_gated_pair": args.stereo_gated_pair,
                "halogen_gated_view": args.halogen_gated_view,
                "halogen_deletion_view": args.halogen_deletion_view,
                "assay_mmp_contrast_card": args.assay_mmp_contrast_card,
                "adjudicate_views": args.adjudicate_views,
                "view_adjudication_repeats": (
                    args.view_adjudication_repeats
                ),
                "stereo_context_view": args.stereo_context_view,
                "functional_groups": not args.no_functional_groups,
                "bond_signature": not args.no_bond_signature,
                "linker_type": not args.no_linker_type,
                "same_scaffold_table": not args.no_same_scaffold_table,
                "constitutional_isomers": args.constitutional_isomers,
                "strict_constitutional_isomers": (
                    args.strict_constitutional_isomers
                ),
                "retrieval_consistency": args.retrieval_consistency,
                "assume_shared_series": args.assume_shared_series,
                "class_contrast_features": not args.no_class_contrast_features,
                "functional_group_neighbors": (
                    args.functional_group_neighbors
                ),
                "pharmacophore_neighbors": args.pharmacophore_neighbors,
                "local_site_support": args.local_site_support,
                "local_site_review": args.local_site_review,
                "local_site_review_repeats": args.local_site_review_repeats,
                "functional_gate": args.functional_gate,
                "functional_max_support": args.functional_max_support,
                "auxiliary": args.auxiliary,
                "topology": args.topology,
                "local_pair_similarity_floor": args.local_pair_similarity_floor,
                "locality_panel": args.locality_panel,
                "natural_neighborhood_panel": args.natural_neighborhood_panel,
                "boundary_potency_panel": args.boundary_potency_panel,
                "natural_neighborhood_size": args.natural_neighborhood_size,
                "activity_weighted_retrieval": args.activity_weighted_retrieval,
                "activity_weighted_morgan_radius": args.activity_weighted_morgan_radius,
                "panel_mmr_relevance_weight": args.panel_mmr_relevance_weight,
                "conflict_review": args.conflict_review,
                "blind_conflict_review": args.blind_conflict_review,
                "blind_review_repeats": args.blind_review_repeats,
                "blind_review_aggregation": (
                    "strict majority of requested LLM labels; retain initial panel otherwise"
                    if args.blind_conflict_review
                    else None
                ),
                "reuse_panel_run": (
                    str(args.reuse_panel_run)
                    if args.reuse_panel_run is not None
                    else None
                ),
                "key_pairs": args.key_pairs,
                "adjudicate": (
                    args.adjudicate
                    or args.adjudicate_all
                    or args.crossfit_error_casebook
                ),
                "adjudicate_all": (
                    args.adjudicate_all or args.crossfit_error_casebook
                ),
                "crossfit_error_casebook": args.crossfit_error_casebook,
                "casebook_cases_per_class": args.casebook_cases_per_class,
                "crossfit_casebook_selection": (
                    "top same-fold retrieval-similar molecules within each "
                    "measured class"
                    if args.crossfit_error_casebook
                    else None
                ),
                "retrieval_aware_adjudication": args.retrieval_aware_adjudication,
                "blind_conflict_adjudication": args.blind_conflict_adjudication,
                "randomize_sides": not args.no_randomize_sides,
                "panel": args.panel or args.panel_only,
                "panel_only": args.panel_only,
                "panel_size": args.panel_size,
                "auto_panel_size": args.auto_panel_size,
                "panel_repeats": args.panel_repeats,
                "strict_panel_vote_majority": args.strict_panel_vote_majority,
                "potency_view": args.potency_view,
                "matched_potency_view": args.matched_potency_view,
                "local_analog_fallback": args.local_analog_fallback,
                "potency_size": args.potency_size,
                "potency_only": args.potency_only,
                "verified_measurements": str(args.verified_measurements),
                "force_panel_decision": args.force_panel_decision,
                "local_only": args.local_only,
                "consensus": args.consensus,
                "stereo_view": args.stereo_view,
                "stereo_limit": args.stereo_limit,
                "no_pairs": args.no_pairs,
                "nearest_view": args.nearest_view,
                "nearest_size": args.nearest_size,
                "extra_filter_counts": extra_filter_counts,
                "auxiliary_assays": auxiliary_assays_used,
            },
            "elapsed_seconds": round(time.time() - started, 2),
            "llm_stats": llm.stats,
            "llm_call_log": llm.call_log,
            "throttle_count": llm.throttle_count,
            "n_calls": len(llm.call_log),
            "recorded_panel_attempts": len(recorded_attempts),
            "recorded_panel_truncations": sum(
                bool(call.get("truncated")) for call in recorded_attempts
            ),
            "recorded_panel_transport_retries": sum(
                len(call.get("retry_failures", [])) for call in recorded_attempts
            ),
            "recorded_panel_response_models": sorted({
                str(call["response_model"]) for call in recorded_attempts
                if call.get("response_model")
            }),
            "crossfit_casebook_audit": {
                "calls": sum(
                    vote.get("stage") == "crossfit_casebook_pair"
                    for vote in all_calls
                ),
                "parsed_successes": sum(
                    vote.get("stage") == "crossfit_casebook_pair"
                    and vote.get("parsed_ok")
                    for vote in all_calls
                ),
                "failed": sum(
                    vote.get("stage") == "crossfit_casebook_pair"
                    and not vote.get("parsed_ok")
                    for vote in all_calls
                ),
                "truncated": sum(
                    vote.get("stage") == "crossfit_casebook_pair"
                    and bool(vote.get("truncated"))
                    for vote in all_calls
                ),
                "transport_retries": sum(
                    len(vote.get("retry_failures", []))
                    for vote in all_calls
                    if vote.get("stage") == "crossfit_casebook_pair"
                ),
                "response_models": sorted({
                    str(vote["response_model"])
                    for vote in all_calls
                    if vote.get("stage") == "crossfit_casebook_pair"
                    and vote.get("response_model")
                }),
            },
            "blind_conflict_review_audit": {
                "triggered": sum(
                    vote.get("stage") == "blind_conflict_adjudication"
                    for vote in all_calls
                ),
                "parsed_successes": sum(
                    vote.get("stage") == "blind_conflict_adjudication"
                    and vote.get("parsed_ok")
                    for vote in all_calls
                ),
                "failed": sum(
                    vote.get("stage") == "blind_conflict_adjudication"
                    and not vote.get("parsed_ok")
                    for vote in all_calls
                ),
                "truncated_attempts": sum(
                    bool(attempt.get("call", {}).get("truncated"))
                    for vote in all_calls
                    if vote.get("stage") == "blind_conflict_adjudication"
                    for attempt in vote.get("attempts", [])
                ),
                "transport_retry_failures": sum(
                    len(attempt.get("call", {}).get("retry_failures", []))
                    for vote in all_calls
                    if vote.get("stage") == "blind_conflict_adjudication"
                    for attempt in vote.get("attempts", [])
                ),
            },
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
