"""Rebuild the training-only gate and the second-stage votes for every fold."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from evaluation import ROOT, aligned, json_data
from panel_stage import BASE_URL, MAX_TOKENS, MODEL

REPOSITORY = ROOT.parents[2]
SOURCE = REPOSITORY / "molactagent/assay_agent/profiles/evidence_review"
sys.path[:0] = [str(SOURCE / "method"), str(SOURCE), str(SOURCE / "scripts")]

import evidence_review as triage

MIN_SUPPORT = 0.70
REPEATS = 3


class ReviewerReplay:
    """Give the original reply to the original parser after checking the request."""

    def __init__(self, dataset, fold, messages, support_status, support_text, coverage):
        source = ROOT / "evidence/reviews/requests" / f"fold-{fold:05d}.json"
        self.saved = json_data(source)
        if dataset != "CHEMBL1136170" or self.saved["fold"] != fold:
            raise ValueError(f"No recorded reviewer requests for {dataset}/{fold}.")
        for name, value in (
            ("messages", messages), ("support_status", support_status),
            ("support_text", support_text), ("active_support_coverage", coverage),
        ):
            if self.saved[name] != value:
                raise ValueError(f"Reviewer {name} differs for {dataset}/{fold}.")
        self.messages = messages
        self.attempts = [
            attempt for review in self.saved["reviews"] for attempt in review["attempts"]
        ]
        self.call_log = []
        self.last_call = None

    def chat(self, *, messages, temperature, tag, max_tokens, response_format):
        index = len(self.call_log)
        attempt = self.attempts[index]
        recorded = attempt["call"]
        if (messages != self.messages or tag != recorded["tag"] or temperature != 0.0
                or max_tokens != MAX_TOKENS or response_format != {"type": "json_object"}
                or recorded.get("response_model") != MODEL):
            raise ValueError(f"Reviewer request differs at {tag}.")
        self.last_call = recorded
        self.call_log.append(recorded)
        return attempt["raw_response"]

    def verify(self, reviews, aggregate):
        if (len(self.call_log) != len(self.attempts) or reviews != self.saved["reviews"]
                or aggregate != self.saved["aggregation"]):
            raise ValueError(f"Reviewer reply parsing or aggregation differs on {self.saved['sample_id']}.")


def run(manifest: list[dict], first_stage: dict, output: Path, *, api_key: str | None):
    triage.ROOT = ROOT
    triage.ROUTE.update(
        api_key=api_key, base_url=BASE_URL, model_name=MODEL, max_tokens=MAX_TOKENS
    )
    calls, gate_rows, predictions = [], [], []
    records_dir = output / "review_evidence"
    records_dir.mkdir()
    live_client = None
    format_retries = 0
    invalid_judgments = 0
    for item in manifest:
        dataset = item["dataset"]
        frame, records = triage.load_task(dataset, ROOT / "data/input_manifest.json", ROOT / "data/measurements.json")
        labels = frame["class_label"].tolist()
        panels = aligned(first_stage[dataset], labels)
        groups = [record.canonical for record in records]
        if len(groups) != item["n"] or len(set(groups)) != len(groups):
            raise ValueError(f"Frozen molecule identities differ for {dataset}.")
        for panel in panels:
            fold = int(panel["fold"])
            train = triage.outer_train_indices(groups, fold)
            members = [index for indices in panel["panel_members"].values() for index in indices]
            if fold in train or len(train) != len(records) - 1 or not set(members) <= set(train):
                raise ValueError(f"Training panel includes a held-out or external record for {dataset}/{fold}.")
            first_label = panel["llm_label"]
            first_confidence = float(panel["llm_confidence"])
            support_coverage = triage.active_support_coverage(records, train)
            status = triage.PairwiseReferenceJudge._local_site_support_status(records[fold], records, train)
            direct_active = bool(status["direct_active_match"])
            dense = support_coverage >= MIN_SUPPORT
            triggered = dense and first_label == "active" and not direct_active
            gate_rows.append({
                "dataset": dataset, "fold": fold, "sample_id": panel["sample_id"], "true": panel["true"],
                "first_stage_prediction": first_label, "active_support_coverage": support_coverage,
                "support_dense": dense, "direct_active_match": direct_active,
                "support_gate_triggered": triggered,
            })
            final_label, confidence, reviewer_label = first_label, first_confidence, ""
            if triggered:
                masked = list(records)
                masked[fold] = replace(records[fold], label="withheld", pchembl=None)
                support_text = triage.PairwiseReferenceJudge._local_site_support_evidence(masked[fold], masked, train)
                messages = triage.build_review_messages(
                    dataset, masked, fold, train, status, support_text, first_label, first_confidence
                )
                if api_key:
                    if live_client is None:
                        live_client = triage.LLMClient(
                            api_key=api_key, base_url=BASE_URL, model_name=MODEL,
                            temperature=0.0, max_tokens=MAX_TOKENS, max_retries=4, timeout=180.0,
                        )
                    client = live_client
                else:
                    client = ReviewerReplay(dataset, fold, messages, status, support_text, support_coverage)
                call_count = len(client.call_log)
                replies, aggregate = triage.run_review(
                    client, messages, tag=f"{dataset}:{fold}:assay_review", repeats=REPEATS
                )
                if not api_key:
                    client.verify(replies, aggregate)
                calls.extend(client.call_log[call_count:])
                format_retries += sum(max(0, len(reply["attempts"]) - 1) for reply in replies)
                invalid_judgments += sum(reply.get("parsed") is None for reply in replies)
                reviewer_label = aggregate["selected_label"] or "Uncertain"
                final_label = reviewer_label
                confidence = aggregate["selected_confidence"]
                triage.write_json(records_dir / f"{dataset}-{fold:05d}.json", {
                    "dataset": dataset, "fold": fold, "sample_id": panel["sample_id"],
                    "active_support_coverage": support_coverage, "support_status": status,
                    "support_text": support_text, "messages": messages,
                    "reviews": replies, "aggregation": aggregate,
                })
            predictions.append({
                "dataset": dataset, "fold": fold, "sample_id": panel["sample_id"], "true": panel["true"],
                "candidate_prediction": final_label, "candidate_confidence": confidence,
                "review_label": reviewer_label, "review_applied": int(triggered),
            })
    audit = {
        "reviewer_calls": len(calls),
        "truncations": sum(bool(call.get("truncated")) for call in calls),
        "transport_retries": sum(len(call.get("retry_failures") or []) for call in calls),
        "format_retries": format_retries,
        "final_invalid_judgments": invalid_judgments,
        "response_models": sorted({call["response_model"] for call in calls if call.get("response_model")}),
        "response_fingerprints": sorted({call["system_fingerprint"] for call in calls if call.get("system_fingerprint")}),
    }
    return predictions, gate_rows, audit
