"""Binary activity classification from labelled reference SMILES."""

from __future__ import annotations

import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace

import pandas as pd

try:
    from ._molecules import CLASSES, activity_weighted_similarities, make_record, tanimoto
    from ._molecular_evidence import (
        TERMINAL_SIMILARITY_FULL_SET,
        TERMINAL_SIMILARITY_LEGACY,
        FinalChoice,
        ReferenceJudge,
    )
except ModuleNotFoundError as exc:
    if exc.name == "rdkit":
        raise ImportError("Install MolActAgent with the [chem] extra to classify SMILES.") from exc
    raise

from ._molecular_profiles import (
    DEFAULT_MOLECULAR_PROFILE, DEFAULT_POLICY, MOLECULAR_PROFILES, normalize_molecular_profile,
    normalize_molecular_policy,
)
from ._molecular_recording import CallRecorder, ReplayClient, digest, runtime_versions
from .config import MOLECULAR_MAX_TOKENS


@dataclass(frozen=True)
class MolecularResult:
    """Decision, reference panel, individual judgments and model-call metadata."""

    identifier: str
    smiles: str
    label: str
    confidence: float
    selected_view: str
    references: list[dict]
    judgments: list[dict]
    calls: list[dict]
    reason: str | None = None
    decision: dict = field(default_factory=dict)
    evidence_references: list[dict] = field(default_factory=list)


def _panel_decision(choices: list[FinalChoice]):
    counts = Counter(choice.label for choice in choices if choice.parsed_ok)
    opposing = {label: counts[label] for label in CLASSES}
    usable = sum(opposing.values())
    required = len(choices) // 2 + 1
    weights = {
        label: sum(choice.confidence for choice in choices if choice.parsed_ok and choice.label == label)
        for label in CLASSES
    }
    decision = {
        "planned": len(choices),
        "counts": {**opposing, "uncertain": counts["Uncertain"],
                   "failed": len(choices) - usable - counts["Uncertain"]},
        "decisive": usable,
        "required": required,
        "weight_totals": weights,
    }
    if usable < required:
        return "Inconclusive", 0.0, {**decision, "method": "insufficient_votes"}
    if opposing["active"] == opposing["inactive"]:
        if math.isclose(weights["active"], weights["inactive"], abs_tol=1e-9):
            return "Inconclusive", 0.0, {**decision, "method": "tie"}
        label = max(CLASSES, key=weights.get)
        return label, weights[label] / sum(weights.values()), {**decision, "method": "score_tiebreak"}
    label = max(CLASSES, key=opposing.get)
    return label, weights[label] / opposing[label], {**decision, "method": "majority"}


def _reference_rows(records, query_index, indices, reference_ids, similarities=None):
    query = records[query_index]
    return [
        {
            "reference": reference_ids[index],
            "position": index,
            "smiles": records[index].canonical,
            "label": records[index].label,
            "similarity": tanimoto(query.morgan, records[index].morgan),
            **({"retrieval_score": similarities[index]} if similarities is not None else {}),
            "pchembl": records[index].pchembl,
        }
        for index in indices
    ]


class MolecularClassifier:
    """Predict active or inactive by contrasting groups of measured references.

    The default compares references from both classes and can review
    specific chemical differences before returning a final decision.
    The focused profile enables local halogen and stereo views. The adaptive
    profile ranks analogs with measured labels and reviews conflicting evidence.
    """

    def __init__(
        self,
        llm_client,
        *,
        endpoint: str = "Binary activity classification.",
        series: str = "",
        task_name: str = "Molecular activity",
        profile: str = DEFAULT_MOLECULAR_PROFILE,
        neighbors: int = DEFAULT_POLICY.neighbors,
        repeats: int = DEFAULT_POLICY.repeats,
        pair_count: int = 3,
        temperature: float = 0.0,
        max_tokens: int = MOLECULAR_MAX_TOKENS,
        response_format: bool = True,
        pchembl_threshold: float | None = None,
        labels_from_pchembl: bool = False,
        workers: int | None = None,
        policy: dict | None = None,
    ):
        profile = normalize_molecular_profile(profile)
        policy = normalize_molecular_policy(policy)
        if profile not in MOLECULAR_PROFILES:
            raise ValueError(f"Profile must be one of {', '.join(MOLECULAR_PROFILES)}.")
        expected_policy = asdict(DEFAULT_POLICY) if profile == DEFAULT_POLICY.name else None
        if policy is not None and policy != expected_policy:
            raise ValueError("The recorded molecular policy does not match this release.")
        if workers is None:
            workers = DEFAULT_POLICY.workers if profile == DEFAULT_POLICY.name else 4
        for name, value in (
            ("neighbors", neighbors), ("repeats", repeats), ("pair_count", pair_count),
            ("max_tokens", max_tokens),
            ("workers", workers)
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")
        if pchembl_threshold is not None and not math.isfinite(pchembl_threshold):
            raise ValueError("pChEMBL threshold must be finite.")
        if labels_from_pchembl and pchembl_threshold is None:
            raise ValueError("Supply a pChEMBL cutoff when the labels are defined by that cutoff.")
        self.client = llm_client
        self.task_name = task_name
        self.profile = profile
        self.neighbors = neighbors
        self.repeats = repeats
        self.pair_count = pair_count
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.response_format = response_format
        self.workers = workers
        self._context = {
            "endpoint": endpoint,
            "series": series,
            "threshold": pchembl_threshold,
            "labels_from_pchembl": labels_from_pchembl,
        }
        self._legacy_panel = isinstance(llm_client, ReplayClient) and llm_client.legacy_panel
        self._context["legacy_panel"] = self._legacy_panel
        self._context["terminal_similarity_policy"] = (
            TERMINAL_SIMILARITY_LEGACY
            if isinstance(llm_client, ReplayClient) and llm_client.legacy_terminal_similarity
            else TERMINAL_SIMILARITY_FULL_SET
        )
        self._records = None
        self._reference_ids = []
        self.recording = None

    @property
    def settings(self):
        settings = {
            "endpoint": self._context["endpoint"],
            "series": self._context["series"],
            "pchembl_threshold": self._context["threshold"],
            "labels_from_pchembl": self._context["labels_from_pchembl"],
            "task_name": self.task_name,
            "profile": self.profile,
            "neighbors": self.neighbors,
            "repeats": self.repeats,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": self.response_format,
            "workers": self.workers,
        }
        if self.profile == DEFAULT_POLICY.name:
            settings["policy"] = asdict(DEFAULT_POLICY)
        if self.profile == "pairwise":
            settings["pair_count"] = self.pair_count
        return settings

    @staticmethod
    def _identifiers(frame, id_column, prefix):
        if id_column is None:
            return [f"{prefix}{position + 1}" for position in range(len(frame))]
        if id_column not in frame.columns:
            raise ValueError(f"Missing column {id_column!r}.")
        raw = frame[id_column]
        identifiers = raw.astype(str).tolist()
        if raw.isna().any() or any(not value.strip() for value in identifiers) or len(set(identifiers)) != len(raw):
            raise ValueError(f"Column {id_column!r} must contain unique, non-empty IDs.")
        return identifiers

    def fit(
        self,
        reference: pd.DataFrame,
        *,
        smiles_column: str = "smiles",
        label_column: str = "label",
        id_column: str | None = None,
        pchembl_column: str | None = None,
    ) -> MolecularClassifier:
        cutoff_labels = self._context["labels_from_pchembl"]
        cutoff = self._context["threshold"]
        if cutoff_labels and not pchembl_column:
            raise ValueError("Supply a pChEMBL column when the labels are defined by its cutoff.")
        required = [smiles_column, label_column] + ([pchembl_column] if pchembl_column else [])
        for name in required:
            if name not in reference.columns:
                raise ValueError(f"Missing reference column {name!r}.")
        labels = reference[label_column].astype(str).str.strip().str.lower().tolist()
        ids = self._identifiers(reference, id_column, "R")
        for identifier, label in zip(ids, labels):
            if label not in CLASSES:
                raise ValueError(f"Reference {identifier!r} needs an active or inactive label.")
        if set(labels) != set(CLASSES):
            raise ValueError("Reference labels must include both active and inactive.")
        values = reference[pchembl_column] if pchembl_column else [None] * len(ids)
        records = []
        by_structure = {}
        groups = {}
        for row, (smiles, identifier, label, measured) in enumerate(
            zip(reference[smiles_column], ids, labels, values)
        ):
            potency = None
            if not pd.isna(measured) and not (isinstance(measured, str) and not measured.strip()):
                try:
                    potency = float(measured)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid pChEMBL value at {identifier!r}.") from exc
                if not math.isfinite(potency):
                    raise ValueError(f"Invalid pChEMBL value at {identifier!r}.")
            if cutoff_labels:
                if potency is None:
                    raise ValueError(f"Missing pChEMBL value at {identifier!r} for the declared cutoff.")
                expected = "active" if potency >= cutoff else "inactive"
                if label != expected:
                    raise ValueError(f"Label at {identifier!r} conflicts with active at pChEMBL ≥ {cutoff:g}.")
            record = make_record(smiles, row, identifier, label, potency)
            previous_id, previous_label = by_structure.setdefault(record.canonical, (identifier, label))
            if previous_label != label:
                raise ValueError(
                    f"References {previous_id!r} and {identifier!r} have conflicting labels for {record.canonical}."
                )
            records.append(record)
            groups.setdefault(record.canonical, []).append(row)
        self._independent_rows = []
        self._replicates = {}
        for group in groups.values():
            representative = next((idx for idx in group if records[idx].pchembl is not None), group[0])
            self._independent_rows.append(representative)
            if len(group) > 1:
                self._replicates[representative] = [
                    {"reference": ids[idx], "position": idx, "pchembl": records[idx].pchembl,
                     "label": records[idx].label,
                     **{key: str(reference.iloc[idx][key]) for key in ("measurement", "source_url")
                        if key in reference and pd.notna(reference.iloc[idx][key])}}
                    for idx in group
                ]
        self._records = records
        self._reference_ids = ids
        self._reference_digest = digest([
            (identifier, row.canonical, row.label, row.pchembl) for identifier, row in zip(ids, records)
        ])
        return self

    def predict(
        self,
        test: pd.DataFrame,
        *,
        smiles_column: str = "smiles",
        id_column: str | None = None,
        record: bool = False,
        _journal=None,
    ) -> list[MolecularResult]:
        if self._records is None:
            raise ValueError("Call fit with labelled reference molecules first.")
        if smiles_column not in test.columns or test.empty:
            raise ValueError(f"The test table needs at least one row with column {smiles_column!r}.")
        ids = self._identifiers(test, id_column, "Q")
        references = self._records
        queries = [
            make_record(smiles, len(references) + row, identifier)
            for row, (smiles, identifier) in enumerate(zip(test[smiles_column], ids))
        ]
        self.recording = None
        inputs = {
            "references": self._reference_digest,
            "queries": digest([(identifier, row.canonical) for identifier, row in zip(ids, queries)]),
        }
        if isinstance(self.client, ReplayClient):
            self.client.begin(self.settings, inputs)
        if _journal is not None:
            _journal.begin()
        recorder = CallRecorder(self.client, keep_responses=record)
        judge = self._make_judge(recorder)
        results = []
        records = references + queries
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for ordinal, (query, identifier) in enumerate(zip(queries, ids)):
                tag = f"query:{ordinal}"
                if _journal is not None:
                    saved = _journal.load(ordinal, identifier, query.canonical)
                    if saved is not None:
                        results.append(MolecularResult(**saved["result"]))
                        recorder.calls.update(saved["calls"])
                        continue
                pool_indices = range(len(references)) if self._legacy_panel else self._independent_rows
                indices = [idx for idx in pool_indices if references[idx].canonical != query.canonical]
                result = self._predict_fold(
                    records, query.row, indices, self._reference_ids, identifier,
                    tag, judge, pool,
                )
                if self._replicates and not self._legacy_panel:
                    rows = result.references + result.evidence_references
                    for judgment in result.judgments:
                        rows.extend(judgment.get("references", []))
                    for row in rows:
                        if row["position"] in self._replicates:
                            row["measurements"] = self._replicates[row["position"]]
                if _journal is not None:
                    calls = {key: call for key, call in recorder.calls.items() if key.startswith(tag + ":")}
                    _journal.save(ordinal, result, calls)
                results.append(result)
        if isinstance(self.client, ReplayClient):
            self.client.verify_complete()
        if record:
            self._save_recording(recorder, inputs)
        return results

    def _save_recording(self, recorder, inputs):
        self.recording = {
            "schema": 2, "model": getattr(self.client, "model_name", "unknown"),
            "versions": runtime_versions(), "settings": self.settings,
            "inputs": inputs, "calls": recorder.calls,
        }

    def predict_loocv(self, *, record: bool = False) -> list[MolecularResult]:
        """Predict each fitted molecule using the other labelled structures.

        The held-out structure and its replicate measurements are excluded from
        the reference set. Fitted row order supplies the fold and prompt indices.
        """
        if self._records is None:
            raise ValueError("Call fit with labelled reference molecules first.")
        if self.profile != DEFAULT_POLICY.name:
            raise ValueError("Leave-one-out evaluation uses the default comparison method.")
        self.recording = None
        inputs = {"references": self._reference_digest, "evaluation": "leave_one_structure_out"}
        if isinstance(self.client, ReplayClient):
            self.client.begin(self.settings, inputs)
        records = self._records.copy()
        recorder = CallRecorder(self.client, keep_responses=record)
        judge = self._make_judge(recorder)
        results = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for fold, query in enumerate(self._records):
                indices = [i for i in self._independent_rows if records[i].canonical != query.canonical]
                records[fold] = replace(query, label="", pchembl=None)
                results.append(self._predict_fold(records, fold, indices, self._reference_ids,
                                                   self._reference_ids[fold], f"{self.task_name}:{fold}", judge, pool))
                records[fold] = query
        if isinstance(self.client, ReplayClient):
            self.client.verify_complete()
        if record:
            self._save_recording(recorder, inputs)
        return results

    def _make_judge(self, recorder):
        if self.profile == DEFAULT_POLICY.name:
            from ._molecular_comparisons import MolecularComparisonJudge

            endpoint = self._context["endpoint"]
            if self._context["labels_from_pchembl"]:
                endpoint = f"{endpoint} Active at pChEMBL ≥ {self._context['threshold']:g}."
            elif self._context["threshold"] is not None:
                endpoint = f"{endpoint} Assay pChEMBL cutoff: {self._context['threshold']:g}."
            return MolecularComparisonJudge(
                recorder, endpoint=endpoint, series=self._context["series"],
                n_pairs=DEFAULT_POLICY.pair_count, max_tokens=self.max_tokens, temperature=self.temperature,
                response_format=self.response_format, include_sidechain_evidence=DEFAULT_POLICY.sidechain_evidence,
                sidechain_min_fragments=DEFAULT_POLICY.sidechain_min_fragments, include_linker_type=DEFAULT_POLICY.linker_type,
                include_constitutional_isomers=DEFAULT_POLICY.constitutional_isomers,
                legacy_assay_wording=isinstance(self.client, ReplayClient) and self.client.legacy_default_prompt,
            )
        return ReferenceJudge(
            recorder, self._context, self.temperature, self.max_tokens, self.response_format,
        )

    def _predict_fold(
        self, records, query_index, indices, reference_ids, identifier, tag, judge, pool,
    ):
        query = records[query_index]
        if {records[index].label for index in indices} != set(CLASSES):
            return MolecularResult(
                identifier, query.canonical, "Inconclusive", 0.0, "none", [], [], [],
                "Both reference classes are required after excluding identical query structures.",
                {"method": "missing_reference_class"},
            )

        if self.profile == DEFAULT_POLICY.name:
            return self._predict_default_fold(records, query_index, indices, reference_ids, identifier, tag, judge, pool)

        if self.profile == "pairwise":
            return self._predict_pairwise_fold(
                records, query_index, indices, reference_ids, identifier, tag, judge, pool,
            )

        unique_references = len({records[index].canonical for index in indices})
        size = 4 if self.neighbors == 8 and unique_references <= 6 else self.neighbors
        similarities = None
        if self.profile == "adaptive":
            similarities = activity_weighted_similarities(records, query_index, indices)
        active, inactive = judge.select_panel(
            records, query_index, indices, n_per_class=size, similarities=similarities,
        )
        retrieval_support = None
        if similarities is not None:
            retrieval_support = {
                "active": sum(similarities[index] for index in active),
                "inactive": sum(similarities[index] for index in inactive),
            }
        messages, reference_positions = judge.build_panel_prompt(
            self.task_name, records, query_index, indices, active, inactive,
            similarities=similarities, retrieval_support=retrieval_support,
        )
        futures = [
            pool.submit(
                judge.judge_panel, messages, tag=f"{tag}:panel:r{repeat}",
                reference_positions=reference_positions,
            )
            for repeat in range(self.repeats)
        ]
        panel_choices = [future.result() for future in futures]
        label, confidence, decision = _panel_decision(panel_choices)
        selected = "panel"
        judgments = [
            self._judgment("panel", repeat, vote) for repeat, vote in enumerate(panel_choices)
        ]
        decision["focused"] = []
        reason = None
        if retrieval_support is not None:
            vote = None
            if not math.isclose(
                retrieval_support["active"], retrieval_support["inactive"], abs_tol=1e-9,
            ):
                vote = max(CLASSES, key=retrieval_support.get)
            decision["retrieval"] = {
                "method": "activity_weighted_morgan",
                "support": retrieval_support,
                "diagnostic_label": vote,
            }
            if label in CLASSES and vote is not None and vote != label:
                review_messages, review_positions = judge.build_review_prompt(
                    self.task_name, records, query_index, indices, active, inactive, similarities,
                )
                review = judge.judge_panel(
                    review_messages, tag=f"{tag}:review", reference_positions=review_positions,
                )
                review_references = _reference_rows(
                    records, query_index, review_positions, reference_ids, similarities,
                )
                judgments.append(self._judgment(
                    "review", 0, review, references=review_references,
                ))
                review_summary = {"initial_label": label, "status": "failed"}
                decision["review"] = review_summary
                if review.parsed_ok:
                    selected = "review"
                    if review.label in CLASSES:
                        label, confidence = review.label, review.confidence
                        review_summary["status"] = "decided"
                    else:
                        label, confidence = "Inconclusive", 0.0
                        review_summary["status"] = "abstained"
                        reason = "The independent review found insufficient evidence for either class."

        if self.profile == "focused" and decision["decisive"] >= decision["required"]:
            focused = self._focused_views(records, query_index, indices, reference_ids, tag, judge, pool)
            for view, choice, evidence in focused:
                judgments.extend(evidence)
                eligible = choice is not None and choice.parsed_ok and choice.label in CLASSES
                applied = {"view": view, "applied": False}
                if not eligible:
                    applied["reason"] = "no_decisive_focused_judgment"
                elif view == "halogen_deletion" and choice.confidence < (0.6 if choice.label == label else 0.5):
                    applied["reason"] = "below_score_threshold"
                else:
                    label, confidence, selected = choice.label, choice.confidence, view
                    applied["applied"] = True
                decision["focused"].append(applied)

        panel = _reference_rows(
            records, query_index, (*active, *inactive), reference_ids, similarities,
        )
        references = _reference_rows(
            records, query_index, reference_positions, reference_ids, similarities,
        )
        calls = [
            value["metadata"] for key, value in sorted(judge.llm.calls.items())
            if key.startswith(f"{tag}:")
        ]
        if label not in CLASSES and reason is None:
            if decision["method"] == "tie":
                reason = "The decisive judgments had equal class counts and model score totals."
            else:
                reason = "Too few model judgments supplied a class with usable evidence."
        return MolecularResult(
            identifier, query.canonical, label, confidence, selected,
            panel, judgments, calls, reason, decision, references,
        )

    def _predict_default_fold(self, records, fold, indices, reference_ids, identifier, tag, judge, pool):
        from ._molecular_decision import assess

        result = assess(judge, records, fold, indices, dataset=self.task_name, tag=tag,
                        neighbors=self.neighbors, repeats=self.repeats, pool=pool)
        references = _reference_rows(records, fold, result.selected_indices, reference_ids)
        evidence = _reference_rows(records, fold, indices, reference_ids)
        judgments = [self._judgment("panel", i, vote) for i, vote in enumerate(result.panel)]
        for i, pair in enumerate(result.pairs):
            label = ("active" if pair.choice == pair.active_side else "inactive") if pair.choice in ("A", "B") else pair.choice
            comparison = {"view": "stereo_pair", "repeat": i, "label": label, "confidence": pair.confidence,
                          "evidence": pair.parsed, "parsed": pair.parsed_ok, "error": pair.error,
                          "call_tag": pair.call.get("tag"), "references": _reference_rows(
                              records, fold, (pair.active_ref, pair.inactive_ref), reference_ids)}
            judgments.append(comparison)
        for view, vote in (("halogen_deletion", result.deletion), ("stereo_gate_pair", result.stereo)):
            if vote:
                judgments.append(self._judgment(view, 0, vote))
        calls = [call["metadata"] for key, call in sorted(judge.llm.calls.items()) if key.startswith(tag + ":")]
        reason = None
        if result.label not in CLASSES:
            reason = "The molecular comparisons did not produce a usable class decision."
            if isinstance(self.client, ReplayClient) and self.client.legacy_default_prompt:
                reason = "The V7 evidence did not produce a usable class decision."
        return MolecularResult(identifier, records[fold].canonical, result.label, result.confidence, result.view,
                               references, judgments, calls, reason, result.decision, evidence)

    def _predict_pairwise_fold(
        self, records, query_index, indices, reference_ids, identifier, tag, judge, pool,
    ):
        pairs = judge.select_pairs(
            records, query_index, indices, self.pair_count, strategy="contrast",
        )
        if not pairs:
            return MolecularResult(
                identifier, records[query_index].canonical, "Inconclusive", 0.0,
                "pairwise", [], [], [],
                "No active/inactive reference pair was available for comparison.",
                {"method": "pairwise_no_comparable_pairs", "planned_pairs": self.pair_count},
            )

        pending = []
        for pair_index, (active, inactive, score) in enumerate(pairs):
            active_side = "A" if (query_index + pair_index) % 2 == 0 else "B"
            messages = judge.build_prompt(
                self.task_name, records, query_index, active, inactive, score,
                train_idx=indices, active_side=active_side,
            )
            future = pool.submit(
                judge.judge, messages, pair_id=pair_index,
                active_ref=active, inactive_ref=inactive,
                tag=f"{tag}:pair{pair_index}", active_side=active_side,
            )
            pending.append((pair_index, active, inactive, score, active_side, future))

        choices = [item[-1].result() for item in pending]
        label, confidence, aggregate = judge.aggregate(choices)
        class_counts = aggregate["counts"]
        decisive = sum(class_counts.values())
        uncertain = sum(choice.parsed_ok and choice.choice == "Uncertain" for choice in choices)
        failed = sum(not choice.parsed_ok for choice in choices)
        required = len(choices) // 2 + 1
        counts = {
            "active": class_counts["active"],
            "inactive": class_counts["inactive"],
            "uncertain": uncertain,
            "failed": failed,
        }
        reason = None
        if decisive < required:
            label, confidence = "Inconclusive", 0.0
            reason = (
                f"Only {decisive} of {len(choices)} pair judgments were decisive; "
                f"at least {required} are required."
            )
        elif label not in CLASSES:
            reason = "The decisive pair judgments gave equal confidence-weighted class support."

        used_positions = list(dict.fromkeys(
            position for _, active, inactive, *_ in pending
            for position in (active, inactive)
        ))
        reference_rows = _reference_rows(records, query_index, used_positions, reference_ids)
        pair_evidence = []
        pair_audit = []
        for pair_index, active, inactive, score, active_side, future in pending:
            vote = future.result()
            pair_label = (
                "active" if vote.choice == vote.active_side else "inactive"
            ) if vote.choice in ("A", "B") else vote.choice
            references = _reference_rows(
                records, query_index, (active, inactive), reference_ids,
            )
            pair_evidence.append({
                "view": "pairwise",
                "repeat": pair_index,
                "label": pair_label,
                "confidence": vote.confidence,
                "evidence": {
                    key: value for key, value in vote.parsed.items()
                    if key in (
                        "rationale", "reference_ids", "counter_reference_ids",
                        "counter_evidence", "smallest_structural_difference",
                        "why_this_pair_is_relevant",
                    )
                },
                "parsed": vote.parsed_ok,
                "error": vote.error,
                "call_tag": vote.call.get("tag"),
                "references": references,
            })
            pair_audit.append({
                "pair_id": pair_index,
                "active_reference_position": active,
                "inactive_reference_position": inactive,
                "retrieval_score": score,
                "active_side": active_side,
                "choice": vote.choice,
                "label": pair_label,
                "confidence": vote.confidence,
                "parsed": vote.parsed_ok,
                "error": vote.error,
            })

        calls = [
            value["metadata"] for key, value in sorted(judge.llm.calls.items())
            if key.startswith(f"{tag}:")
        ]
        decision = {
            "method": (
                "insufficient_votes" if decisive < required
                else "tie" if label not in CLASSES
                else "pairwise_confidence_weighted_vote"
            ),
            "planned": len(choices),
            "planned_pairs": self.pair_count,
            "selected_pairs": len(pairs),
            "counts": counts,
            "weights": aggregate["weights"],
            "decisive": decisive,
            "required": required,
            "pairs": pair_audit,
        }
        return MolecularResult(
            identifier, records[query_index].canonical, label, confidence,
            "pairwise", reference_rows, pair_evidence, calls, reason,
            decision, reference_rows,
        )

    @staticmethod
    def _judgment(view, number, decision, *, references=None):
        judgment = {
            "view": view,
            "repeat": number,
            "label": decision.label,
            "confidence": decision.confidence,
            "evidence": {
                key: decision.parsed[key]
                for key in ("class_contrast", "test_position", "counter_evidence", "rationale",
                            "scaffold_type", "halogen_change_interpretation", "terminal_class_match",
                            "smallest_structural_difference", "why_this_pair_is_relevant",
                            "reference_ids", "counter_reference_ids")
                if key in decision.parsed
            },
            "parsed": decision.parsed_ok,
            "error": decision.error,
            "call_tag": decision.call.get("tag"),
        }
        if references is not None:
            judgment["references"] = references
        return judgment

    def _focused_views(self, records, query_index, indices, reference_ids, tag, judge, pool):
        views = []
        deletion = judge.build_halogen_deletion_prompt(self.task_name, records, query_index, indices)
        if deletion:
            messages, related = deletion
            choice = judge.judge_panel(messages, tag=f"{tag}:halogen_deletion", reference_positions=related)
            references = _reference_rows(records, query_index, related, reference_ids)
            evidence = self._judgment("halogen_deletion", 0, choice, references=references)
            views.append(("halogen_deletion", choice, [evidence]))
        stereo = judge.build_stereo_gate_pair_prompt(self.task_name, records, query_index, indices)
        if not stereo:
            return views
        pairs = judge.select_pairs(records, query_index, indices, 3, strategy="contrast")
        if not pairs:
            return views
        pair_futures = []
        for pair_index, (active, inactive, score) in enumerate(pairs):
            active_side = "A" if (query_index + pair_index) % 2 == 0 else "B"
            prompt = judge.build_prompt(
                self.task_name, records, query_index, active, inactive, score,
                train_idx=indices, active_side=active_side,
            )
            pair_futures.append(pool.submit(
                judge.judge, prompt, pair_id=pair_index, active_ref=active,
                inactive_ref=inactive, tag=f"{tag}:pair{pair_index}", active_side=active_side,
            ))
        messages, related = stereo
        choice = judge.judge_panel(messages, tag=f"{tag}:stereo_gate_pair", reference_positions=related)
        choices = [future.result() for future in pair_futures]
        evidence = [
            {
                "view": "stereo_pair", "repeat": pair_index,
                "label": ("active" if vote.choice == vote.active_side else "inactive")
                if vote.choice in ("A", "B") else vote.choice,
                "confidence": vote.confidence,
                "evidence": {key: value for key, value in vote.parsed.items()
                             if key in ("rationale", "reference_ids", "counter_reference_ids", "counter_evidence",
                                        "smallest_structural_difference", "why_this_pair_is_relevant")},
                "parsed": vote.parsed_ok, "error": vote.error,
                "call_tag": vote.call.get("tag"),
                "references": _reference_rows(
                    records, query_index, (vote.active_ref, vote.inactive_ref), reference_ids,
                ),
            }
            for pair_index, vote in enumerate(choices)
        ]
        references = _reference_rows(records, query_index, related, reference_ids)
        evidence.append(self._judgment("stereo_gate_pair", 0, choice, references=references))
        if choice.parsed_ok and choice.label in CLASSES and choice.confidence >= 0.6:
            views.append(("stereo_gate_pair", choice, evidence))
        else:
            label, confidence, summary = judge.aggregate(choices)
            eligible = sum(summary["counts"].values()) >= len(choices) // 2 + 1
            decision = FinalChoice(label, confidence, {}, "", {}, eligible and label in CLASSES)
            views.append(("stereo_pair", decision, evidence))
        return views
