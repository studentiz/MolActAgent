"""Reference-panel LLM classification for the eight molecular tasks.

This is an experimental path, kept outside the production package.  It keeps
the MolActAgent contract that matters here:

    similar reference retrieval -> structural/property comparison
    -> LLM judgement -> evidence aggregation

The numerical retrieval layer never writes the final label.  It only chooses
which measured reference compounds the LLM sees.  The deterministic control
uses the same panels and replaces every LLM judgement with a similarity-weighted
reference vote.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "scripts")]

from prepare_features import (
    DESCRIPTOR_DESCRIPTIONS,
    DESCRIPTOR_FUNCS,
)

RDLogger.DisableLog("rdApp.*")

CLASSES = ("active", "inactive")
VIEW_NAMES = ("maccs", "morgan", "descriptor")

TASK_CONTEXT: dict[str, dict[str, str]] = {
    "CHEMBL5727467": {
        "endpoint": (
            "Dopamine D2 receptor (DRD2) functional assay; supplied labels use "
            "pChEMBL >= 7 as active."
        ),
        "series": "Synthetic flavanone derivatives.",
    },
    "CHEMBL1137856": {
        "endpoint": (
            "IKr potassium-channel blockade; supplied labels use pChEMBL >= 7 "
            "as active."
        ),
        "series": "Small-molecule antiarrhythmic candidates.",
    },
    "CHEMBL1136294": {
        "endpoint": (
            "PPAR-gamma binding/agonist series; supplied labels use pChEMBL "
            ">= 7 as active."
        ),
        "series": "Synthetic aryloxazolidine derivatives.",
    },
    "CHEMBL1136170": {
        "endpoint": (
            "PPAR-gamma binding/agonist series; supplied labels use pChEMBL "
            ">= 7 as active."
        ),
        "series": "Synthetic thiazolidine derivatives.",
    },
    "CHEMBL1134689": {
        "endpoint": (
            "Mu-opioid receptor binding/potency series; supplied labels use "
            "pChEMBL >= 7 as active."
        ),
        "series": "Dipeptide analogues.",
    },
    "CHEMBL3393026": {
        "endpoint": (
            "Opioid-receptor binding/potency series. The source description "
            "mentions ORL-1, while the supplied labels align with the "
            "mu-opioid measurements in the source document. Use the supplied "
            "active/inactive labels, not the receptor name, as the target."
        ),
        "series": "Nitrogen-containing heterocyclic compounds.",
    },
    "CHEMBL1131001": {
        "endpoint": (
            "Acetylcholinesterase inhibition; supplied labels use pChEMBL >= 7 "
            "as active."
        ),
        "series": "Synthetic indole/carbamate derivatives.",
    },
    "BSLT16": {
        "endpoint": (
            "Brine-shrimp lethality classification; supplied labels are the "
            "measured active/inactive class assignments."
        ),
        "series": "Natural products and related compounds.",
    },
}
LABEL_CUTOFFS: dict[str, float] = {}

_CATALOG_CONTEXT = ROOT / "data/improvement/task_catalog_context.json"
if _CATALOG_CONTEXT.exists():
    for _dataset, _context in json.loads(
        _CATALOG_CONTEXT.read_text()
    ).items():
        TASK_CONTEXT.setdefault(
            _dataset,
            {
                "endpoint": str(_context["endpoint"]),
                "series": str(_context["series"]),
            },
        )


def canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol)


def scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(core) if core.GetNumAtoms() else ""
    except Exception:
        return ""


def fingerprint(mol: Chem.Mol, kind: str):
    if kind == "maccs":
        return MACCSkeys.GenMACCSKeys(mol)
    if kind == "morgan":
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    raise ValueError(kind)


def tanimoto(a, b) -> float:
    return float(DataStructs.TanimotoSimilarity(a, b))


def safe_parse_json(raw: str) -> dict | None:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, count=1).strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)):
        if abs(float(value)) >= 1000:
            return f"{float(value):.1f}"
        return f"{float(value):.{digits}f}"
    return str(value)


@dataclass
class MoleculeRecord:
    row: int
    smiles: str
    canonical: str
    label: str
    mol: Chem.Mol
    scaffold: str
    descriptors: dict[str, float]
    maccs: Any
    morgan: Any
    maccs_bits: set[int]
    retrieval_morgan: Any | None = None
    pchembl: float | None = None
    auxiliary: dict[str, float] = field(default_factory=dict)
    retrieval_embedding: np.ndarray | None = None

    @property
    def retrieval_fingerprint(self):
        return self.morgan if self.retrieval_morgan is None else self.retrieval_morgan


@dataclass
class RetrievalView:
    name: str
    query_scores: list[tuple[int, float]]
    panel: list[int]
    panel_scores: dict[int, float]


@dataclass
class ViewJudgement:
    view: str
    label: str
    confidence: float
    parsed: dict[str, Any]
    raw_response: str
    call: dict[str, Any]
    parsed_ok: bool
    error: str | None = None


@dataclass
class FoldResult:
    dataset: str
    fold: int
    sample_id: str
    true: str
    llm_label: str
    llm_confidence: float
    llm_views: list[ViewJudgement]
    llm_adjudication: dict[str, Any] | None
    no_llm_label: str
    no_llm_confidence: float
    no_llm_pchembl_label: str
    no_llm_pchembl_confidence: float
    no_llm_pchembl_estimate: float | None
    no_llm_views: dict[str, dict[str, Any]]
    retrieval: dict[str, dict[str, Any]]
    flags: list[str] = field(default_factory=list)


class ReferenceLLMClassifier:
    def __init__(
        self,
        llm_client,
        *,
        k_per_class: int = 3,
        max_tokens: int = 16384,
        temperature: float = 0.0,
        response_format: bool = True,
    ):
        self.llm = llm_client
        self.k_per_class = k_per_class
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_response_format = response_format

    @staticmethod
    def records_from_frame(
        frame: pd.DataFrame,
        smiles_col: str = "canonical_smiles",
        label_col: str = "class_label",
        pchembl_by_canonical: dict[str, float] | None = None,
        auxiliary_by_canonical: dict[str, dict[str, float]] | None = None,
        retrieval_morgan_radius: int = 2,
    ) -> list[MoleculeRecord]:
        if retrieval_morgan_radius not in {1, 2}:
            raise ValueError("Retrieval Morgan radius must be 1 or 2.")
        pchembl_by_canonical = pchembl_by_canonical or {}
        auxiliary_by_canonical = auxiliary_by_canonical or {}
        records: list[MoleculeRecord] = []
        for row, (smiles, label) in enumerate(
            zip(frame[smiles_col], frame[label_col])
        ):
            mol = Chem.MolFromSmiles(str(smiles))
            if mol is None:
                raise ValueError(f"Invalid SMILES at row {row}: {smiles}")
            desc = {
                name: float(func(mol)) if func(mol) is not None else float("nan")
                for name, func in DESCRIPTOR_FUNCS.items()
            }
            fp_maccs = fingerprint(mol, "maccs")
            fp_morgan = fingerprint(mol, "morgan")
            retrieval_morgan = (
                fp_morgan
                if retrieval_morgan_radius == 2
                else AllChem.GetMorganFingerprintAsBitVect(
                    mol, retrieval_morgan_radius, nBits=fp_morgan.GetNumBits()
                )
            )
            maccs_arr = np.asarray(fp_maccs, dtype=int)
            records.append(
                MoleculeRecord(
                    row=row,
                    smiles=str(smiles),
                    canonical=Chem.MolToSmiles(mol),
                    label=str(label),
                    mol=mol,
                    scaffold=scaffold_smiles(mol),
                    descriptors=desc,
                    maccs=fp_maccs,
                    morgan=fp_morgan,
                    maccs_bits=set(np.flatnonzero(maccs_arr).tolist()),
                    retrieval_morgan=retrieval_morgan,
                    pchembl=pchembl_by_canonical.get(Chem.MolToSmiles(mol)),
                    auxiliary=auxiliary_by_canonical.get(
                        Chem.MolToSmiles(mol), {}
                    ),
                )
            )
        return records

    @staticmethod
    def _descriptor_matrix(records: list[MoleculeRecord]) -> np.ndarray:
        return np.asarray(
            [[r.descriptors[n] for n in DESCRIPTOR_FUNCS] for r in records],
            dtype=float,
        )

    def retrieve(
        self,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
    ) -> dict[str, RetrievalView]:
        query = records[query_idx]
        train_records = [records[i] for i in train_idx]
        train_labels = np.asarray([r.label for r in train_records])
        views: dict[str, RetrievalView] = {}

        for view_name, attr in (("maccs", "maccs"), ("morgan", "morgan")):
            scores = [
                tanimoto(getattr(query, attr), getattr(records[i], attr))
                for i in train_idx
            ]
            views[view_name] = self._pick_panel(
                view_name, train_idx, train_labels, scores
            )

        desc_all = self._descriptor_matrix(records)
        mean = np.nanmean(desc_all[train_idx], axis=0)
        scale = np.nanstd(desc_all[train_idx], axis=0)
        scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0
        z = (desc_all - mean) / scale
        distances = np.sqrt(np.nansum((z[train_idx] - z[query_idx]) ** 2, axis=1))
        # A bounded similarity keeps descriptor distances comparable with
        # Tanimoto scores without changing their ranking.
        sims = 1.0 / (1.0 + distances)
        views["descriptor"] = self._pick_panel(
            "descriptor", train_idx, train_labels, sims.tolist()
        )
        return views

    def _pick_panel(
        self,
        name: str,
        train_idx: list[int],
        train_labels: np.ndarray,
        scores: list[float],
    ) -> RetrievalView:
        order = np.argsort(-np.asarray(scores))
        chosen: list[int] = []
        panel_scores: dict[int, float] = {}
        for cls in CLASSES:
            cls_positions = [pos for pos in order if train_labels[pos] == cls]
            for pos in cls_positions[: self.k_per_class]:
                global_idx = int(train_idx[int(pos)])
                if global_idx not in chosen:
                    chosen.append(global_idx)
                    panel_scores[global_idx] = float(scores[int(pos)])
        return RetrievalView(
            name=name,
            query_scores=[
                (int(idx), float(score)) for idx, score in zip(train_idx, scores)
            ],
            panel=chosen,
            panel_scores=panel_scores,
        )

    @staticmethod
    def _class_summary(records: list[MoleculeRecord], train_idx: list[int]) -> str:
        lines = []
        for cls in CLASSES:
            subset = [records[i] for i in train_idx if records[i].label == cls]
            if not subset:
                continue
            lines.append(f"{cls}: n={len(subset)}")
            measured = [
                r.pchembl for r in subset if r.pchembl is not None
            ]
            if measured:
                lines.append(
                    f"  measured_pchembl: median={_fmt(np.median(measured))} "
                    f"range={_fmt(min(measured))}..{_fmt(max(measured))} "
                    f"n_at_or_above_7={sum(v >= 7 for v in measured)}/{len(measured)}"
                )
            for name in DESCRIPTOR_FUNCS:
                vals = np.asarray([r.descriptors[name] for r in subset], dtype=float)
                vals = vals[np.isfinite(vals)]
                if not len(vals):
                    continue
                lines.append(
                    f"  {name}: median={_fmt(np.median(vals))} "
                    f"range={_fmt(vals.min())}..{_fmt(vals.max())}"
                )
        return "\n".join(lines)

    @staticmethod
    def _matched_pair_block(
        records: list[MoleculeRecord],
        train_idx: list[int],
        query: MoleculeRecord,
        view: RetrievalView,
    ) -> str:
        score_by_ref = dict(view.query_scores)
        active = [i for i in train_idx if records[i].label == "active"]
        inactive = [i for i in train_idx if records[i].label == "inactive"]
        pairs = []
        for a in active:
            for i in inactive:
                pair_similarity = tanimoto(records[a].morgan, records[i].morgan)
                test_similarity = 0.5 * (
                    score_by_ref.get(a, 0.0) + score_by_ref.get(i, 0.0)
                )
                score = 0.6 * pair_similarity + 0.4 * test_similarity
                pairs.append((score, a, i, pair_similarity))
        pairs.sort(reverse=True)
        lines = []
        for score, a, i, pair_similarity in pairs[:3]:
            for ref_idx in (a, i):
                ref = records[ref_idx]
                lines.append(
                    f"PAIR MEMBER REFERENCE {ref_idx}: label={ref.label}; "
                    f"pchembl={_fmt(ref.pchembl)}; "
                    f"test_similarity={_fmt(score_by_ref.get(ref_idx, 0.0))}; "
                    f"scaffold={ref.scaffold or '(acyclic)'}; SMILES={ref.smiles}"
                )
            lines.append(
                f"pair_structural_similarity={_fmt(pair_similarity)}; "
                f"pair_selection_score={_fmt(score)}\n"
            )
        return "\n".join(lines)

    def build_view_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        view: RetrievalView,
        strategy: str = "balanced",
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(dataset, {"endpoint": "Binary activity classification.", "series": ""})
        panel_rows = []
        for ref_idx in view.panel:
            ref = records[ref_idx]
            row = [
                f"REFERENCE {ref_idx}",
                f"label: {ref.label}",
                f"retrieval_similarity: {_fmt(view.panel_scores.get(ref_idx, 0.0))}",
                (
                    f"measured_pchembl: {_fmt(ref.pchembl)} "
                    f"(threshold for active = 7.0)"
                    if ref.pchembl is not None
                    else "measured_pchembl: not supplied"
                ),
                f"SMILES: {ref.smiles}",
                f"Murcko_scaffold: {ref.scaffold or '(acyclic)'}",
                "properties:",
            ]
            for name in DESCRIPTOR_FUNCS:
                row.append(
                    f"  {name}={_fmt(ref.descriptors[name])} "
                    f"(delta_vs_test={_fmt(ref.descriptors[name] - query.descriptors[name])})"
                )
            panel_rows.append("\n".join(row))

        class_summary = self._class_summary(records, train_idx)
        strategy_instructions = {
            "nearest": (
                "NEAREST-ANALOGUE STRATEGY\n"
                "Start from the single most similar reference across both classes. "
                "If the test differs from it by only a small substituent or one "
                "methylene, treat the reference's measured potency as the anchor. "
                "Do not infer a class switch unless a matched pair or a clear "
                "mechanistic discontinuity supports it."
            ),
            "matched_pair": (
                "MATCHED-PAIR STRATEGY\n"
                "First identify the active/inactive pair that shares the test's "
                "scaffold and terminal group and is closest to the test. Use the "
                "structural change between that pair to infer the direction of the "
                "test's potency. Do not borrow a linker trend from a different "
                "terminal series when a closer matched pair exists."
            ),
            "property_boundary": (
                "PROPERTY-BOUNDARY STRATEGY\n"
                "Use the measured pChEMBL values and class-level property ranges to "
                "locate the test relative to the 7.0 activity boundary. Structural "
                "similarity alone is not enough; a single shared substructure must "
                "not outweigh a consistent property and potency pattern."
            ),
        }.get(strategy, "")
        pair_block = ""
        if strategy == "matched_pair":
            pair_block = (
                "\nMATCHED REFERENCE PAIRS (ranked by pair similarity and test proximity)\n"
                + self._matched_pair_block(records, train_idx, query, view)
                + "\n"
            )
        system = (
            "You are a medicinal chemist making a binary activity call from a "
            "small set of measured reference compounds. You must reason from "
            "the supplied structures and property measurements. Do not assume "
            "that the most similar compound is always correct: activity cliffs, "
            "stereochemistry, and functional-group changes can reverse the "
            "outcome. Be concise and return only the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {query.smiles}
Murcko scaffold: {query.scaffold or '(acyclic)'}
Continuous target: withheld for the test compound; do not assume it.
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}  # {DESCRIPTOR_DESCRIPTIONS[name]}' for name in DESCRIPTOR_FUNCS)}

RETRIEVAL VIEW: {view.name.upper()}
The panel below contains the most similar measured references from each class
under this view. Similarity is a retrieval aid, not a label or a vote.

{chr(10).join(panel_rows)}

CLASS-LEVEL REFERENCE CONTEXT (all training references, not only the panel)
{class_summary}
{pair_block}
{strategy_instructions}

DECISION
Compare the test compound with the active and inactive references. Focus on
the structural transformation that distinguishes the classes, then use the
property measurements as supporting evidence. A shared scaffold or a close
analogue is informative but not conclusive. Weigh counter-evidence explicitly.
When measured pChEMBL values are supplied for references, use them to judge
where the test compound is likely to fall relative to the activity threshold
of 7.0. Borderline reference values (for example 6.9 or 7.1) are weak evidence,
not automatic labels. Estimate the test's pChEMBL only when the analogues
support it; otherwise return null.

OUTPUT (JSON only, no markdown fences, no prose outside the object)
{{
  "label": "active" or "inactive" or "Unknown",
  "confidence": 0.0 to 1.0,
  "pchembl_estimate": estimated pChEMBL value or null,
  "nearest_reference": integer reference id or null,
  "structural_comparison": "1-2 sentences comparing scaffolds, substituents, and stereochemistry",
  "property_comparison": "1-2 sentences comparing the most informative properties",
  "active_evidence": ["up to 3 short observations"],
  "inactive_evidence": ["up to 3 short observations"],
  "counter_evidence": "one sentence, or 'none significant'",
  "uncertainty": "one sentence",
  "rationale": "1-3 sentences explaining the final call"
}}

Use "Unknown" only if the evidence genuinely cannot distinguish the classes.
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def judge_view(
        self,
        messages: list[dict],
        *,
        tag: str,
        max_retries: int = 2,
    ) -> ViewJudgement:
        raw = ""
        last_error = None
        current = messages
        for attempt in range(max_retries + 1):
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs)
                parsed = safe_parse_json(raw)
                if parsed is None:
                    last_error = "response was not valid JSON"
                else:
                    label = parsed.get("label")
                    if label not in (*CLASSES, "Unknown"):
                        last_error = f"invalid label {label!r}"
                    else:
                        try:
                            conf = float(parsed.get("confidence", 0.0))
                        except (TypeError, ValueError):
                            conf = 0.0
                        conf = max(0.0, min(1.0, conf))
                        parsed["confidence"] = conf
                        return ViewJudgement(
                            view=tag.split(":")[-1],
                            label=str(label),
                            confidence=conf,
                            parsed=parsed,
                            raw_response=raw,
                            call=dict(getattr(self.llm, "last_call", None) or {}),
                            parsed_ok=True,
                        )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                current = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"The previous response was unusable: {last_error}. "
                            "Return the complete JSON object with a valid label "
                            "and confidence."
                        ),
                    },
                ]
        return ViewJudgement(
            view=tag.split(":")[-1],
            label="Unknown",
            confidence=0.0,
            parsed={},
            raw_response=raw,
            call=dict(getattr(self.llm, "last_call", None) or {}),
            parsed_ok=False,
            error=last_error,
        )

    @staticmethod
    def aggregate_views(judgements: list[ViewJudgement]) -> tuple[str, float, list[str]]:
        flags: list[str] = []
        weights = {cls: 0.0 for cls in CLASSES}
        for judgement in judgements:
            if judgement.label in weights and judgement.parsed_ok:
                weights[judgement.label] += max(judgement.confidence, 1e-6)
            elif not judgement.parsed_ok:
                flags.append(f"view_parse_failure:{judgement.view}")
        if not any(weights.values()):
            return "Inconclusive", 0.0, flags + ["no_decisive_llm_view"]
        ordered = sorted(weights.items(), key=lambda item: item[1], reverse=True)
        if ordered[0][1] == ordered[1][1]:
            return "Inconclusive", 0.0, flags + ["llm_view_tie"]
        total = sum(weights.values())
        return ordered[0][0], ordered[0][1] / total, flags

    def build_adjudication_prompt(
        self,
        dataset: str,
        query: MoleculeRecord,
        judgements: list[ViewJudgement],
    ) -> list[dict]:
        context = TASK_CONTEXT.get(dataset, {"endpoint": "Binary activity classification.", "series": ""})
        blocks = []
        for judgement in judgements:
            p = judgement.parsed
            blocks.append(
                f"VIEW {judgement.view}\n"
                f"label={judgement.label}; confidence={_fmt(judgement.confidence)}; "
                f"parse_ok={judgement.parsed_ok}\n"
                f"structural_comparison={p.get('structural_comparison', '')}\n"
                f"property_comparison={p.get('property_comparison', '')}\n"
                f"active_evidence={json.dumps(p.get('active_evidence', []), ensure_ascii=False)}\n"
                f"inactive_evidence={json.dumps(p.get('inactive_evidence', []), ensure_ascii=False)}\n"
                f"counter_evidence={p.get('counter_evidence', '')}\n"
                f"rationale={p.get('rationale', '')}"
            )
        system = (
            "You are the final adjudicator in a reference-based molecular "
            "classification. Three retrieval views have independently compared "
            "the test compound with measured active and inactive references. "
            "Resolve their disagreement using chemical evidence, not a vote. "
            "Return only the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Test SMILES: {query.smiles}
Test scaffold: {query.scaffold or '(acyclic)'}

INDEPENDENT VIEW JUDGEMENTS
{chr(10).join(blocks)}

Decide the final label. If the evidence is genuinely ambiguous, return
"Unknown". Do not invent measurements.

OUTPUT (JSON only)
{{
  "label": "active" or "inactive" or "Unknown",
  "confidence": 0.0 to 1.0,
  "decisive_evidence": "the evidence that resolves the disagreement",
  "counter_evidence": "the strongest contrary evidence",
  "rationale": "2-4 sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def adjudicate(
        self,
        dataset: str,
        query: MoleculeRecord,
        judgements: list[ViewJudgement],
        *,
        tag: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        messages = self.build_adjudication_prompt(dataset, query, judgements)
        raw = ""
        last_error = None
        for attempt in range(3):
            try:
                kwargs = dict(
                    messages=messages,
                    temperature=self.temperature,
                    tag=f"{tag}_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs)
                parsed = safe_parse_json(raw)
                if parsed and parsed.get("label") in (*CLASSES, "Unknown"):
                    try:
                        parsed["confidence"] = max(
                            0.0, min(1.0, float(parsed.get("confidence", 0.0)))
                        )
                    except (TypeError, ValueError):
                        parsed["confidence"] = 0.0
                    parsed["_raw_response"] = raw
                    parsed["_call"] = dict(
                        getattr(self.llm, "last_call", None) or {}
                    )
                    return parsed, None
                last_error = "invalid adjudication JSON or label"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
        return None, last_error

    @staticmethod
    def no_llm_view(
        records: list[MoleculeRecord],
        view: RetrievalView,
    ) -> dict[str, Any]:
        weights = {cls: 0.0 for cls in CLASSES}
        counts = {cls: 0 for cls in CLASSES}
        for ref_idx in view.panel:
            ref = records[ref_idx]
            weight = max(view.panel_scores.get(ref_idx, 0.0), 1e-9)
            weights[ref.label] += weight
            counts[ref.label] += 1
        total = sum(weights.values())
        if total <= 0 or weights["active"] == weights["inactive"]:
            label = "Inconclusive"
            confidence = 0.0
        else:
            label = max(weights, key=weights.get)
            confidence = abs(weights["active"] - weights["inactive"]) / total
        measured = [
            (max(view.panel_scores.get(ref_idx, 0.0), 1e-9), records[ref_idx].pchembl)
            for ref_idx in view.panel
            if records[ref_idx].pchembl is not None
        ]
        pchembl_estimate = None
        pchembl_label = "Inconclusive"
        pchembl_confidence = 0.0
        if measured:
            denominator = sum(weight for weight, _ in measured)
            pchembl_estimate = sum(
                weight * value for weight, value in measured
            ) / denominator
            pchembl_label = "active" if pchembl_estimate >= 7.0 else "inactive"
            pchembl_confidence = min(1.0, abs(pchembl_estimate - 7.0) / 1.0)
        return {
            "label": label,
            "confidence": confidence,
            "weights": weights,
            "counts": counts,
            "pchembl_estimate": pchembl_estimate,
            "pchembl_label": pchembl_label,
            "pchembl_confidence": pchembl_confidence,
        }

    @staticmethod
    def aggregate_no_llm(views: dict[str, dict[str, Any]]) -> tuple[str, float]:
        weights = {cls: 0.0 for cls in CLASSES}
        for result in views.values():
            if result["label"] in weights:
                weights[result["label"]] += max(result["confidence"], 1e-6)
        if not any(weights.values()) or weights["active"] == weights["inactive"]:
            return "Inconclusive", 0.0
        total = sum(weights.values())
        label = max(weights, key=weights.get)
        return label, weights[label] / total

    @staticmethod
    def aggregate_no_llm_pchembl(
        views: dict[str, dict[str, Any]],
    ) -> tuple[str, float, float | None]:
        estimates = [
            (view["pchembl_confidence"], view["pchembl_estimate"])
            for view in views.values()
            if view.get("pchembl_estimate") is not None
        ]
        if not estimates:
            label, confidence = ReferenceLLMClassifier.aggregate_no_llm(views)
            return label, confidence, None
        total_weight = sum(max(weight, 1e-9) for weight, _ in estimates)
        estimate = sum(
            max(weight, 1e-9) * value for weight, value in estimates
        ) / total_weight
        label = "active" if estimate >= 7.0 else "inactive"
        confidence = min(1.0, abs(estimate - 7.0) / 1.0)
        return label, confidence, estimate
