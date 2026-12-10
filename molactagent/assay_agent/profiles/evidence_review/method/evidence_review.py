"""Build the assay-specific evidence review used by MolActAgent."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def outer_train_indices(molecule_groups: list[str], fold: int) -> list[int]:
    """Return only molecules outside the held-out query's structure group."""
    query_group = molecule_groups[fold]
    return [
        index
        for index, group in enumerate(molecule_groups)
        if group != query_group
    ]


from molactagent.llm import LLMClient
from pairwise_llm import PairwiseReferenceJudge, safe_parse_json
from reference_llm import TASK_CONTEXT, ReferenceLLMClassifier, _fmt, tanimoto
from molactagent.assay_agent.api_support import ROUTE, write_json


def load_task(
    dataset: str,
    manifest_path: Path,
    measurements_path: Path,
):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next((entry for entry in manifest if entry["dataset"] == dataset), None)
    if item is None:
        raise ValueError(f"{dataset} is not in the assay reproduction manifest.")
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
    initial_label: str,
    initial_confidence: float,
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
label={initial_label}; confidence={_fmt(initial_confidence)}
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
