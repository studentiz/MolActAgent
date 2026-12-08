"""Decisions from the reference comparisons and follow-up reviews."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from ._molecular_profiles import DEFAULT_POLICY
from ._molecules import CLASSES
from ._molecular_comparisons import FinalChoice, PairChoice


@dataclass
class Assessment:
    label: str
    confidence: float
    view: str
    selected_indices: list[int]
    panel: list[FinalChoice]
    deletion: FinalChoice | None
    stereo: FinalChoice | None
    pairs: list[PairChoice]
    decision: dict


def panel_decision(judgments, *, minimum_active):
    usable = [vote for vote in judgments if vote.parsed_ok and vote.label in CLASSES]
    counts = Counter(vote.label for vote in usable)
    weights = {label: sum(max(vote.confidence, 1e-6) for vote in usable if vote.label == label)
               for label in CLASSES}
    if not usable or weights["active"] == weights["inactive"]:
        label, method = "Inconclusive", "tie" if usable else "no_class_votes"
    elif counts["active"] == counts["inactive"]:
        label, method = max(weights, key=weights.get), "score_tiebreak"
    else:
        label, method = max(CLASSES, key=counts.__getitem__), "majority"
    if minimum_active is not None and counts["active"] >= minimum_active and label != "active":
        label, method = "active", "active_vote_threshold"
    if label == "Inconclusive":
        confidence = 0.0
    elif method == "score_tiebreak":
        confidence = weights[label] / sum(weights.values())
    else:
        confidence = float(np.mean([vote.confidence for vote in usable if vote.label == label]))
    uncertain = sum(vote.parsed_ok and vote.label == "Uncertain" for vote in judgments)
    decision = {
        "planned": len(judgments), "decisive": len(usable), "required": 1,
        "counts": {**{name: counts[name] for name in CLASSES}, "uncertain": uncertain,
                   "failed": len(judgments) - len(usable) - uncertain},
        "weight_totals": weights, "method": method,
    }
    return label, confidence, decision


def _opposite_active(records, fold, indices):
    query = records[fold]
    constitution = Chem.MolToSmiles(query.mol, isomericSmiles=False)
    return any(records[i].label == "active" and records[i].canonical != query.canonical
               and Chem.MolToSmiles(records[i].mol, isomericSmiles=False) == constitution for i in indices)


def assess(judge, records, fold, indices, *, dataset, tag, neighbors, repeats, pool):
    size = DEFAULT_POLICY.small_panel_neighbors if neighbors == DEFAULT_POLICY.neighbors and len(indices) + 1 <= DEFAULT_POLICY.small_task_limit else neighbors
    active, inactive = judge.select_panel(records, fold, indices, n_per_class=size)
    stereo_prompt = None
    pairs = []
    if DEFAULT_POLICY.stereochemical_review and _opposite_active(records, fold, indices):
        stereo_prompt = judge.build_stereo_gate_pair_prompt(dataset, records, fold, indices)
        pair_futures = []
        for i, (a, b, score) in enumerate(judge.select_pairs(records, fold, indices, judge.n_pairs, strategy=judge.pair_strategy)):
            side = "A" if (fold + i) % 2 == 0 else "B"
            prompt = judge.build_prompt(dataset, records, fold, a, b, score, train_idx=indices, active_side=side)
            pair_futures.append(pool.submit(judge.judge, prompt, pair_id=i, active_ref=a, inactive_ref=b,
                                            tag=f"{tag}:pair{i}:r0", active_side=side))
        pairs = [future.result() for future in pair_futures]

    messages = judge.build_panel_prompt(dataset, records, fold, indices, active, inactive)
    futures = [pool.submit(judge.judge_panel, messages, tag=f"{tag}:panel:r{repeat}", force_decision=DEFAULT_POLICY.force_panel_class)
               for repeat in range(repeats)]
    judgments = [future.result() for future in futures]
    label, confidence, decision = panel_decision(judgments, minimum_active=DEFAULT_POLICY.active_votes)
    decision["initial_label"] = label
    decision["active_vote_minimum"] = DEFAULT_POLICY.active_votes
    decision["focused"] = []
    view = "panel"

    deletion_prompt = judge.build_halogen_deletion_prompt(dataset, records, fold, indices) if DEFAULT_POLICY.halogen_deletion else None
    deletion = judge.judge_panel(deletion_prompt, tag=f"{tag}:halogen_deletion") if deletion_prompt else None
    if deletion is not None:
        cutoff = DEFAULT_POLICY.halogen_agreement_confidence if deletion.label == label else DEFAULT_POLICY.halogen_change_confidence
        applied = deletion.parsed_ok and deletion.label in CLASSES and deletion.confidence >= cutoff
        decision["focused"].append({"view": "halogen_deletion", "label": deletion.label,
                                    "confidence": deletion.confidence, "applied": applied})
        if applied:
            view, label, confidence = "halogen_deletion", deletion.label, deletion.confidence

    stereo = judge.judge_panel(stereo_prompt, tag=f"{tag}:stereo_gate_pair") if stereo_prompt else None
    if pairs:
        if stereo and stereo.parsed_ok and stereo.label in CLASSES and stereo.confidence >= DEFAULT_POLICY.stereo_confidence:
            view, label, confidence = "stereo_gate_pair", stereo.label, stereo.confidence
        else:
            pair_label, pair_confidence, _ = judge.aggregate(pairs)
            if pair_label in CLASSES:
                view, label, confidence = "stereo_pair", pair_label, pair_confidence
        decision["focused"].append({"view": "stereo_gate_pair", "label": stereo.label if stereo else "Inconclusive",
                                    "confidence": stereo.confidence if stereo else 0.0, "applied": view == "stereo_gate_pair"})
    return Assessment(label, confidence, view, active + inactive, judgments, deletion, stereo, pairs, decision)
