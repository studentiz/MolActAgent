"""Pairwise reference judging for molecular activity classification."""

from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from auxiliary_measurements import describe_auxiliary
from reference_llm import (
    CLASSES,
    TASK_CONTEXT,
    MoleculeRecord,
    ReferenceLLMClassifier,
    _fmt,
    safe_parse_json,
    tanimoto,
)


@dataclass
class PairChoice:
    pair_id: int
    active_ref: int
    inactive_ref: int
    choice: str
    confidence: float
    parsed: dict[str, Any]
    raw_response: str
    call: dict[str, Any]
    parsed_ok: bool
    error: str | None = None
    active_side: str = "A"


@dataclass
class FinalChoice:
    label: str
    confidence: float
    parsed: dict[str, Any]
    raw_response: str
    call: dict[str, Any]
    parsed_ok: bool
    error: str | None = None


class PairwiseReferenceJudge:
    def __init__(
        self,
        llm_client,
        *,
        n_pairs: int = 3,
        max_tokens: int = 16384,
        temperature: float = 0.0,
        response_format: bool = True,
        pair_strategy: str = "contrast",
        include_class_prior: bool = True,
        include_structural_differences: bool = True,
        include_local_evidence: bool = False,
        include_local_regression: bool = False,
        include_key_pairs: bool = False,
        include_topology: bool = False,
        include_auxiliary: bool = False,
        include_sidechain_evidence: bool = False,
        sidechain_min_fragments: int = 4,
        include_local_analogs: bool = False,
        include_stereo_transfer: bool = False,
        include_one_fragment_cliff: bool = False,
        include_functional_groups: bool = True,
        include_bond_signature: bool = True,
        functional_gate: bool = False,
        functional_max_support: int = 1,
        functional_refs: bool = True,
    ):
        self.llm = llm_client
        self.n_pairs = n_pairs
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_response_format = response_format
        self.pair_strategy = pair_strategy
        self.include_class_prior = include_class_prior
        self.include_structural_differences = include_structural_differences
        self.include_local_evidence = include_local_evidence
        self.include_local_regression = include_local_regression
        self.include_key_pairs = include_key_pairs
        self.include_topology = include_topology
        self.include_auxiliary = include_auxiliary
        self.include_sidechain_evidence = include_sidechain_evidence
        self.sidechain_min_fragments = sidechain_min_fragments
        self.include_local_analogs = include_local_analogs
        self.include_stereo_transfer = include_stereo_transfer
        self.include_one_fragment_cliff = include_one_fragment_cliff
        self.include_functional_groups = include_functional_groups
        self.include_bond_signature = include_bond_signature
        self.functional_gate = functional_gate
        self.functional_max_support = functional_max_support
        self.functional_refs = functional_refs

    def _topology_text(self, ref: MoleculeRecord) -> str:
        if not self.include_topology:
            return ""
        return f"topology[{self._topology_signature(ref)}]; "

    def _auxiliary_text(self, dataset: str, ref: MoleculeRecord) -> str:
        if not self.include_auxiliary:
            return ""
        return f"auxiliary_measurements={describe_auxiliary(dataset, ref.auxiliary)}; "

    @staticmethod
    def select_pairs(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        n_pairs: int,
        strategy: str = "legacy",
    ) -> list[tuple[int, int, float]]:
        query = records[query_idx]
        active = [i for i in train_idx if records[i].label == "active"]
        inactive = [i for i in train_idx if records[i].label == "inactive"]
        q_bits = set(records[query_idx].morgan.GetOnBits())
        candidates = []
        for a in active:
            sim_a = tanimoto(query.morgan, records[a].morgan)
            a_bits = set(records[a].morgan.GetOnBits())
            for i in inactive:
                sim_i = tanimoto(query.morgan, records[i].morgan)
                pair_sim = tanimoto(records[a].morgan, records[i].morgan)
                if strategy == "legacy":
                    score = 0.6 * pair_sim + 0.4 * 0.5 * (sim_a + sim_i)
                else:
                    i_bits = set(records[i].morgan.GetOnBits())
                    contrast = a_bits ^ i_bits
                    query_difference = (q_bits ^ a_bits) | (q_bits ^ i_bits)
                    shared_query_difference = (
                        (q_bits ^ a_bits) & (q_bits ^ i_bits)
                    ) - contrast
                    shared_fraction = (
                        len(shared_query_difference) / len(query_difference)
                        if query_difference
                        else 0.0
                    )
                    aligned = sum(
                        1
                        for bit in contrast
                        if (bit in q_bits) == (bit in a_bits)
                        and (bit in q_bits) != (bit in i_bits)
                    )
                    alignment = aligned / len(contrast) if contrast else 0.0
                    score = (
                        0.40 * 0.5 * (sim_a + sim_i)
                        + 0.20 * pair_sim
                        + 0.35 * (1.0 - shared_fraction)
                        + 0.05 * alignment
                    )
                candidates.append(
                    {
                        "a": a,
                        "i": i,
                        "score": float(score),
                        "pair_sim": float(pair_sim),
                    }
                )

        candidates.sort(
            key=lambda item: (
                -item["score"],
                -item["pair_sim"],
                item["a"],
                item["i"],
            )
        )
        selected = []
        while candidates and len(selected) < n_pairs:
            best_idx = 0
            best_adjusted = -np.inf
            for idx, candidate in enumerate(candidates):
                active_reuse = sum(
                    item["a"] == candidate["a"] for item in selected
                )
                inactive_reuse = sum(
                    item["i"] == candidate["i"] for item in selected
                )
                adjusted = candidate["score"] - 0.035 * (
                    active_reuse + inactive_reuse
                )
                if adjusted > best_adjusted:
                    best_adjusted = adjusted
                    best_idx = idx
            chosen = candidates.pop(best_idx)
            selected.append(chosen)
        return [
            (item["a"], item["i"], float(item["score"]))
            for item in selected
        ]

    @staticmethod
    def select_panel(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        n_per_class: int = 4,
    ) -> tuple[list[int], list[int]]:
        query = records[query_idx]
        active = sorted(
            (i for i in train_idx if records[i].label == "active"),
            key=lambda i: (-tanimoto(query.morgan, records[i].morgan), i),
        )
        inactive = sorted(
            (i for i in train_idx if records[i].label == "inactive"),
            key=lambda i: (-tanimoto(query.morgan, records[i].morgan), i),
        )
        return active[:n_per_class], inactive[:n_per_class]

    @staticmethod
    def select_stereo_pairs(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        limit: int = 3,
    ) -> list[tuple[int, int, float]]:
        query = records[query_idx]
        groups: dict[str, list[int]] = {}
        for idx in train_idx:
            key = Chem.MolToSmiles(records[idx].mol, isomericSmiles=False)
            groups.setdefault(key, []).append(idx)
        candidates = []
        for members in groups.values():
            active = [idx for idx in members if records[idx].label == "active"]
            inactive = [
                idx for idx in members if records[idx].label == "inactive"
            ]
            if not active or not inactive:
                continue
            for a in active:
                for i in inactive:
                    score = max(
                        tanimoto(query.morgan, records[a].morgan),
                        tanimoto(query.morgan, records[i].morgan),
                    )
                    candidates.append((score, a, i))
        candidates.sort(reverse=True)
        return [
            (a, i, float(score)) for score, a, i in candidates[:limit]
        ]

    @staticmethod
    def _element_signature(ref: MoleculeRecord) -> str:
        counts = Counter(atom.GetSymbol() for atom in ref.mol.GetAtoms())
        keys = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si")
        return ", ".join(f"{key}={counts[key]}" for key in keys if counts[key])

    @staticmethod
    def _halogen_count(ref: MoleculeRecord) -> int:
        return sum(
            atom.GetSymbol() in {"F", "Cl", "Br", "I"}
            for atom in ref.mol.GetAtoms()
        )

    @staticmethod
    def _functional_signature(ref: MoleculeRecord) -> str:
        patterns = {
            "hydroxyl": "[OX2H]",
            "methoxy": "[OX2][CH3]",
            "ether": "[OD2]([#6])[#6]",
            "carboxyl": "[CX3](=O)[OX2H1]",
            "ester": "[CX3](=O)[OX2][#6]",
            "amide": "[NX3][CX3](=O)",
            "urea": "[NX3][CX3](=O)[NX3]",
            "nitrile": "[CX2]#N",
            "azide": "[N-]=[N+]=N",
            "halogen": "[F,Cl,Br,I]",
            "thioether": "[SX2]([#6])[#6]",
        }
        parts = []
        for name, smarts in patterns.items():
            query = Chem.MolFromSmarts(smarts)
            count = len(ref.mol.GetSubstructMatches(query)) if query else 0
            if count:
                parts.append(f"{name}={count}")
        return ", ".join(parts) if parts else "none"

    @staticmethod
    def _bond_signature(ref: MoleculeRecord) -> str:
        counts = Counter(
            "aromatic"
            if bond.GetIsAromatic()
            else {
                1.0: "single",
                1.5: "aromatic",
                2.0: "double",
                3.0: "triple",
            }.get(float(bond.GetBondTypeAsDouble()), "other")
            for bond in ref.mol.GetBonds()
        )
        return ", ".join(
            f"{name}={counts[name]}"
            for name in ("single", "double", "triple", "aromatic", "other")
            if counts[name]
        ) or "none"

    @staticmethod
    def _has_opposite_exact_reference(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
    ) -> bool:
        query_key = Chem.MolToSmiles(query.mol, isomericSmiles=False)
        query_isomer = Chem.MolToSmiles(query.mol, isomericSmiles=True)
        return any(
            Chem.MolToSmiles(records[idx].mol, isomericSmiles=False)
            == query_key
            and Chem.MolToSmiles(records[idx].mol, isomericSmiles=True)
            != query_isomer
            for idx in train_idx
        )

    @staticmethod
    def _ring_signature(ref: MoleculeRecord) -> str:
        ring_atoms = Counter(
            atom.GetSymbol() for atom in ref.mol.GetAtoms() if atom.IsInRing()
        )
        ring_sizes = Counter(
            len(ring) for ring in ref.mol.GetRingInfo().AtomRings()
        )
        atom_text = ", ".join(
            f"{key}={ring_atoms[key]}"
            for key in ("C", "N", "O", "S")
            if ring_atoms[key]
        )
        size_text = ", ".join(
            f"{size}-membered={count}"
            for size, count in sorted(ring_sizes.items())
        )
        return f"ring_atoms[{atom_text or 'none'}]; sizes[{size_text or 'none'}]"

    @staticmethod
    def _sidechain_signature(ref: MoleculeRecord) -> str:
        """Show Murcko-core substituents so local R-group changes are explicit."""
        try:
            core = MurckoScaffold.GetScaffoldForMol(ref.mol)
            sidechains = Chem.ReplaceCore(ref.mol, core, labelByIndex=True)
            if sidechains is None:
                return "none"
            fragments = Chem.GetMolFrags(
                sidechains,
                asMols=True,
                sanitizeFrags=True,
            )
        except Exception:
            return "unavailable"
        values = sorted(
            Chem.MolToSmiles(fragment, isomericSmiles=True)
            for fragment in fragments
        )
        return " | ".join(values) if values else "none"

    @classmethod
    def _terminal_similarity(
        cls,
        query: MoleculeRecord,
        ref: MoleculeRecord,
    ) -> float:
        """Compare Murcko sidechain fragments by substructure, not text."""
        query_fragments = cls._sidechain_signature(query).split(" | ")
        ref_fragments = cls._sidechain_signature(ref).split(" | ")
        best = 0.0
        for query_text in query_fragments:
            query_mol = Chem.MolFromSmiles(query_text)
            if query_mol is None:
                continue
            query_fp = AllChem.GetMorganFingerprintAsBitVect(
                query_mol, 2, nBits=1024
            )
            for ref_text in ref_fragments:
                ref_mol = Chem.MolFromSmiles(ref_text)
                if ref_mol is None:
                    continue
                ref_fp = AllChem.GetMorganFingerprintAsBitVect(
                    ref_mol, 2, nBits=1024
                )
                best = max(best, tanimoto(query_fp, ref_fp))
        if best == 0.0:
            return SequenceMatcher(
                None,
                cls._sidechain_signature(query),
                cls._sidechain_signature(ref),
            ).ratio()
        return best

    @classmethod
    def _sidechain_fragment_count(cls, ref: MoleculeRecord) -> int:
        signature = cls._sidechain_signature(ref)
        if signature in {"none", "unavailable"}:
            return 0
        return len(signature.split(" | "))

    @staticmethod
    def _stereo_signature(ref: MoleculeRecord) -> str:
        try:
            centers = Chem.FindMolChiralCenters(
                ref.mol,
                includeUnassigned=True,
                useLegacyImplementation=False,
            )
        except TypeError:
            centers = Chem.FindMolChiralCenters(ref.mol, includeUnassigned=True)
        if not centers:
            return "none specified"
        return "; ".join(f"atom {idx}: {cip}" for idx, cip in centers)

    @staticmethod
    def _maccs_differences(
        query: MoleculeRecord,
        active: MoleculeRecord,
        inactive: MoleculeRecord,
    ) -> str:
        q_bits = query.maccs_bits
        a_bits = active.maccs_bits
        i_bits = inactive.maccs_bits
        lines = []
        for key in sorted(a_bits ^ i_bits)[:10]:
            pattern = MACCSkeys.smartsPatts.get(key, ("?", 0))[0]
            lines.append(
                f"  bit {key} ({pattern}); "
                f"test={int(key in q_bits)}, A={int(key in a_bits)}, "
                f"B={int(key in i_bits)}"
            )
        shared_query_difference = (
            (q_bits ^ a_bits) & (q_bits ^ i_bits)
        ) - (a_bits ^ i_bits)
        for key in sorted(shared_query_difference)[:5]:
            pattern = MACCSkeys.smartsPatts.get(key, ("?", 0))[0]
            lines.append(
                f"  test-specific bit {key} ({pattern}); "
                f"test={int(key in q_bits)}, A={int(key in a_bits)}, "
                f"B={int(key in i_bits)}"
            )
        return "\n".join(lines) if lines else "  none in MACCS keys"

    @staticmethod
    def _class_contrast_features(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 10,
    ) -> str:
        active = [idx for idx in train_idx if records[idx].label == "active"]
        inactive = [
            idx for idx in train_idx if records[idx].label == "inactive"
        ]
        if not active or not inactive:
            return "  no class contrast available"
        scored = []
        for key in range(1, 167):
            active_count = sum(key in records[idx].maccs_bits for idx in active)
            inactive_count = sum(
                key in records[idx].maccs_bits for idx in inactive
            )
            active_fraction = active_count / len(active)
            inactive_fraction = inactive_count / len(inactive)
            difference = active_fraction - inactive_fraction
            if abs(difference) >= 0.35:
                scored.append(
                    (
                        -abs(difference),
                        key,
                        active_count,
                        inactive_count,
                        active_fraction,
                        inactive_fraction,
                    )
                )
        scored.sort()
        lines = []
        for _, key, active_count, inactive_count, af, inf in scored[:limit]:
            pattern = MACCSkeys.smartsPatts.get(key, ("?", 0))[0]
            lines.append(
                f"  bit {key} ({pattern}): "
                f"active={active_count}/{len(active)}, "
                f"inactive={inactive_count}/{len(inactive)}, "
                f"test={int(key in query.maccs_bits)}"
            )
        return "\n".join(lines) if lines else "  no strong MACCS contrast"

    @staticmethod
    def _stereochemical_matched_pairs(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 6,
    ) -> str:
        groups: dict[str, list[int]] = {}
        for idx in train_idx:
            key = Chem.MolToSmiles(records[idx].mol, isomericSmiles=False)
            groups.setdefault(key, []).append(idx)
        query_key = Chem.MolToSmiles(query.mol, isomericSmiles=False)
        exact_lines = []
        related_lines = []
        for key, members in groups.items():
            active = [idx for idx in members if records[idx].label == "active"]
            inactive = [
                idx for idx in members if records[idx].label == "inactive"
            ]
            if not active or not inactive:
                continue
            marker = (
                "TEST_CONSTITUTION_MATCH"
                if key == query_key
                else "RELATED_CONSTITUTION"
            )
            target = exact_lines if key == query_key else related_lines
            for a in active[:2]:
                for i in inactive[:2]:
                    target.append(
                        f"  [{marker}] active "
                        f"{Chem.MolToSmiles(records[a].mol, isomericSmiles=True)} "
                        f"pChEMBL={_fmt(records[a].pchembl)} "
                        f"stereo[{PairwiseReferenceJudge._stereo_signature(records[a])}] "
                        f"| inactive {Chem.MolToSmiles(records[i].mol, isomericSmiles=True)} "
                        f"pChEMBL={_fmt(records[i].pchembl)} "
                        f"stereo[{PairwiseReferenceJudge._stereo_signature(records[i])}]"
                    )
                    if len(target) >= limit:
                        break
                if len(target) >= limit:
                    break
        lines = exact_lines + related_lines
        return "\n".join(lines) if lines else "  no matched stereochemical pairs"

    @staticmethod
    def _same_scaffold_neighbors(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 8,
    ) -> str:
        """Show measured references sharing the test's exact Murcko scaffold."""
        if not query.scaffold:
            return "  no Murcko scaffold; use the nearest local analogs"
        candidates = sorted(
            (
                idx
                for idx in train_idx
                if records[idx].scaffold == query.scaffold
            ),
            key=lambda idx: (-tanimoto(query.morgan, records[idx].morgan), idx),
        )
        lines = []
        for idx in candidates[:limit]:
            ref = records[idx]
            lines.append(
                f"  ref={idx}; label={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"halogens={PairwiseReferenceJudge._halogen_count(ref)}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}; "
                f"sidechains[{PairwiseReferenceJudge._sidechain_signature(ref)}]"
            )
        return "\n".join(lines) if lines else "  no exact-scaffold reference"

    @staticmethod
    def _cip_signature(ref: MoleculeRecord) -> str:
        try:
            centers = Chem.FindMolChiralCenters(
                ref.mol,
                includeUnassigned=True,
                useLegacyImplementation=False,
            )
        except TypeError:
            centers = Chem.FindMolChiralCenters(
                ref.mol,
                includeUnassigned=True,
            )
        values = sorted(str(cip) for _, cip in centers)
        return "[" + ",".join(values) + "]" if values else "[]"

    @staticmethod
    def _topology_signature(ref: MoleculeRecord) -> str:
        """Describe generic linker length and heterocycle attachment topology."""
        mol = ref.mol
        rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
        aromatic = [
            ring
            for ring in rings
            if len(ring) >= 6
            and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        ]

        def shortest_path(start: int, end: int) -> list[int] | None:
            queue = deque([(start, [start])])
            seen = {start}
            while queue:
                node, path = queue.popleft()
                if node == end:
                    return path
                for neighbor in mol.GetAtomWithIdx(node).GetNeighbors():
                    idx = neighbor.GetIdx()
                    if idx not in seen:
                        seen.add(idx)
                        queue.append((idx, path + [idx]))
            return None

        linker_atoms = 0
        for pos, first in enumerate(aromatic):
            for second in aromatic[pos + 1 :]:
                if first & second:
                    continue
                for start in first:
                    for end in second:
                        path = shortest_path(start, end)
                        if path is None:
                            continue
                        non_ring = sum(
                            1
                            for idx in path
                            if not any(idx in ring for ring in aromatic)
                        )
                        linker_atoms = max(linker_atoms, non_ring)

        attachments = []
        for ring in rings:
            if len(ring) != 5 or not any(
                mol.GetAtomWithIdx(idx).GetSymbol() != "C" for idx in ring
            ):
                continue
            for attachment in ring:
                for neighbor in mol.GetAtomWithIdx(attachment).GetNeighbors():
                    anchor = neighbor.GetIdx()
                    if anchor in ring or not mol.GetAtomWithIdx(
                        anchor
                    ).GetIsAromatic():
                        continue
                    aromatic_ring = next(
                        (candidate for candidate in aromatic if anchor in candidate),
                        None,
                    )
                    if aromatic_ring is None:
                        continue
                    for ring_atom in aromatic_ring:
                        for substituent in mol.GetAtomWithIdx(
                            ring_atom
                        ).GetNeighbors():
                            sub_idx = substituent.GetIdx()
                            if sub_idx in aromatic_ring or sub_idx in ring:
                                continue
                            path = shortest_path(anchor, ring_atom)
                            if path is not None:
                                attachments.append(
                                    (
                                        len(path) - 1,
                                        substituent.GetSymbol(),
                                    )
                                )
        attachment_text = "none"
        if attachments:
            distance, element = min(attachments)
            position = {1: "ortho", 2: "meta", 3: "para"}.get(
                distance, f"distance_{distance}"
            )
            attachment_text = f"{position}({element})"
        return (
            f"aryl_linker_atoms={linker_atoms}; "
            f"terminal_heterocycle_attachment={attachment_text}"
        )

    @staticmethod
    def _matched_pair_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 5,
        include_topology: bool = False,
    ) -> str:
        """Rank local active/inactive pairs by structural and query proximity.

        The block is evidence for the LLM, not a label rule.  It is especially
        useful for small analog series where a global MACCS prevalence contrast
        can swamp a single local substituent or linker change.
        """
        active = [idx for idx in train_idx if records[idx].label == "active"]
        inactive = [
            idx for idx in train_idx if records[idx].label == "inactive"
        ]
        candidates = []
        for a in active:
            for i in inactive:
                pair_similarity = tanimoto(
                    records[a].morgan, records[i].morgan
                )
                test_a = tanimoto(query.morgan, records[a].morgan)
                test_i = tanimoto(query.morgan, records[i].morgan)
                scaffold_match = (
                    records[a].scaffold == records[i].scaffold
                    and bool(records[a].scaffold)
                )
                difference = (
                    records[a].maccs_bits ^ records[i].maccs_bits
                )
                heavy_delta = abs(
                    records[a].descriptors["HeavyAtomCount"]
                    - records[i].descriptors["HeavyAtomCount"]
                )
                score = (
                    0.40 * pair_similarity
                    + 0.35 * (0.5 * (test_a + test_i))
                    + 0.15 * float(scaffold_match)
                    + 0.10 * (1.0 - min(len(difference), 25) / 25.0)
                )
                candidates.append(
                    {
                        "a": a,
                        "i": i,
                        "score": score,
                        "pair_similarity": pair_similarity,
                        "test_a": test_a,
                        "test_i": test_i,
                        "scaffold_match": scaffold_match,
                        "difference": difference,
                        "heavy_delta": heavy_delta,
                    }
                )
        candidates.sort(
            key=lambda item: (
                -item["score"],
                -item["pair_similarity"],
                item["a"],
                item["i"],
            )
        )
        selected = []
        used_active = set()
        used_inactive = set()
        while candidates and len(selected) < limit:
            best_idx = 0
            best_adjusted = -np.inf
            for idx, item in enumerate(candidates):
                reuse = (
                    int(item["a"] in used_active)
                    + int(item["i"] in used_inactive)
                )
                adjusted = item["score"] - 0.08 * reuse
                if adjusted > best_adjusted:
                    best_adjusted = adjusted
                    best_idx = idx
            chosen = candidates.pop(best_idx)
            selected.append(chosen)
            used_active.add(chosen["a"])
            used_inactive.add(chosen["i"])

        lines = []
        for pair_no, item in enumerate(selected, start=1):
            a = records[item["a"]]
            i = records[item["i"]]
            active_only = sorted(item["difference"] & a.maccs_bits)
            inactive_only = sorted(item["difference"] & i.maccs_bits)
            active_patterns = [
                f"{bit}:{MACCSkeys.smartsPatts.get(bit, ('?', 0))[0]}"
                for bit in active_only[:3]
            ]
            inactive_patterns = [
                f"{bit}:{MACCSkeys.smartsPatts.get(bit, ('?', 0))[0]}"
                for bit in inactive_only[:3]
            ]
            topology_a = (
                f"topology[{PairwiseReferenceJudge._topology_signature(a)}]; "
                if include_topology
                else ""
            )
            topology_i = (
                f"topology[{PairwiseReferenceJudge._topology_signature(i)}]; "
                if include_topology
                else ""
            )
            lines.append(
                "\n".join(
                    (
                        f"[LOCAL PAIR {pair_no}] active_ref={item['a']} "
                        f"inactive_ref={item['i']} "
                        f"score={_fmt(item['score'])} "
                        f"pair_similarity={_fmt(item['pair_similarity'])} "
                        f"test_to_active={_fmt(item['test_a'])} "
                        f"test_to_inactive={_fmt(item['test_i'])} "
                        f"shared_scaffold={item['scaffold_match']} "
                        f"heavy_atom_delta={_fmt(item['heavy_delta'])}",
                        f"  active: pChEMBL={_fmt(a.pchembl)}; "
                        f"{topology_a}"
                        f"functional_groups[{PairwiseReferenceJudge._functional_signature(a)}]; "
                        f"sidechains[{PairwiseReferenceJudge._sidechain_signature(a)}]; "
                        f"SMILES={Chem.MolToSmiles(a.mol, isomericSmiles=True)}",
                        f"  inactive: pChEMBL={_fmt(i.pchembl)}; "
                        f"{topology_i}"
                        f"functional_groups[{PairwiseReferenceJudge._functional_signature(i)}]; "
                        f"sidechains[{PairwiseReferenceJudge._sidechain_signature(i)}]; "
                        f"SMILES={Chem.MolToSmiles(i.mol, isomericSmiles=True)}",
                        f"  active_only_maccs={active_patterns or 'none'}; "
                        f"inactive_only_maccs={inactive_patterns or 'none'}",
                    )
                )
            )
        return "\n".join(lines) if lines else "  no local matched pairs"

    @staticmethod
    def _stereochemical_transfer(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 4,
    ) -> str:
        """Show analogous opposite-stereochemistry pairs ranked by query proximity."""
        groups: dict[str, list[int]] = {}
        for idx in train_idx:
            key = Chem.MolToSmiles(records[idx].mol, isomericSmiles=False)
            groups.setdefault(key, []).append(idx)
        query_key = Chem.MolToSmiles(query.mol, isomericSmiles=False)
        query_cip = PairwiseReferenceJudge._cip_signature(query)
        candidates = []
        for key, members in groups.items():
            active = [idx for idx in members if records[idx].label == "active"]
            inactive = [
                idx for idx in members if records[idx].label == "inactive"
            ]
            if not active or not inactive:
                continue
            for a in active:
                for i in inactive:
                    if Chem.MolToSmiles(
                        records[a].mol, isomericSmiles=True
                    ) == Chem.MolToSmiles(
                        records[i].mol, isomericSmiles=True
                    ):
                        continue
                    proximity = max(
                        tanimoto(query.morgan, records[a].morgan),
                        tanimoto(query.morgan, records[i].morgan),
                    )
                    exact = key == query_key
                    candidates.append(
                        (
                            exact,
                            proximity,
                            a,
                            i,
                        )
                    )
        candidates.sort(
            key=lambda item: (-int(item[0]), -item[1], item[2], item[3])
        )
        lines = []
        for exact, proximity, a, i in candidates[:limit]:
            marker = (
                "TEST_CONSTITUTION_MATCH"
                if exact
                else "RELATED_CONSTITUTION"
            )
            lines.append(
                f"  [{marker}] active={a} pChEMBL={_fmt(records[a].pchembl)} "
                f"stereo={PairwiseReferenceJudge._cip_signature(records[a])} "
                f"SMILES={Chem.MolToSmiles(records[a].mol, isomericSmiles=True)}"
                f" | inactive={i} pChEMBL={_fmt(records[i].pchembl)} "
                f"stereo={PairwiseReferenceJudge._cip_signature(records[i])} "
                f"SMILES={Chem.MolToSmiles(records[i].mol, isomericSmiles=True)}"
                f" | query_stereo={query_cip} "
                f"query_matches_active_stereo="
                f"{query_cip == PairwiseReferenceJudge._cip_signature(records[a])} "
                f"query_matches_inactive_stereo="
                f"{query_cip == PairwiseReferenceJudge._cip_signature(records[i])} "
                f"query_proximity={_fmt(proximity)}"
            )
        return "\n".join(lines) if lines else "  no analogous stereochemical pairs"

    @staticmethod
    def _exact_constitution_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
    ) -> str:
        query_key = Chem.MolToSmiles(query.mol, isomericSmiles=False)
        lines = []
        for idx in train_idx:
            ref = records[idx]
            if Chem.MolToSmiles(ref.mol, isomericSmiles=False) != query_key:
                continue
            lines.append(
                f"  [TEST_CONSTITUTION_MATCH] ref={idx}: label={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"isomeric_match="
                f"{Chem.MolToSmiles(ref.mol, isomericSmiles=True) == Chem.MolToSmiles(query.mol, isomericSmiles=True)}; "
                f"stereo={PairwiseReferenceJudge._cip_signature(ref)}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}"
            )
        if not lines:
            return "  no exact-constitution reference in this training fold"
        return "\n".join(lines)

    @staticmethod
    def _mcs_difference(
        query: MoleculeRecord,
        ref: MoleculeRecord,
        timeout: int = 1,
    ) -> tuple[float, int, list[str], list[str]] | None:
        """Return a local MCS difference, or None when it is not informative."""
        try:
            result = rdFMCS.FindMCS(
                [query.mol, ref.mol],
                timeout=timeout,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                atomCompare=rdFMCS.AtomCompare.CompareElements,
                bondCompare=rdFMCS.BondCompare.CompareOrder,
            )
            if result.numAtoms < 4 or not result.smartsString:
                return None
            core = Chem.MolFromSmarts(result.smartsString)
            if core is None:
                return None

            def fragments(mol: Chem.Mol) -> list[str]:
                replaced = Chem.ReplaceCore(
                    mol,
                    core,
                    labelByIndex=True,
                )
                if replaced is None:
                    return []
                parts = Chem.GetMolFrags(
                    replaced,
                    asMols=True,
                    sanitizeFrags=True,
                )
                return sorted(
                    Chem.MolToSmiles(part, isomericSmiles=True)
                    for part in parts
                )

            query_fragments = fragments(query.mol)
            ref_fragments = fragments(ref.mol)
            denominator = max(query.mol.GetNumAtoms(), ref.mol.GetNumAtoms())
            fraction = result.numAtoms / denominator if denominator else 0.0
            return fraction, int(result.numAtoms), query_fragments, ref_fragments
        except Exception:
            return None

    @staticmethod
    def _local_analog_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        candidate_idx: list[int],
        limit: int = 6,
        min_mcs_fraction: float = 0.55,
    ) -> str:
        """Show MCS-local substituent differences for retrieved references.

        The table makes a one-atom or one-ring change visible instead of
        requiring the LLM to infer it from two long SMILES strings.  It is
        deliberately descriptive: measured labels and pChEMBL values remain
        the evidence, and the LLM decides how to interpret the direction.
        """
        candidates = []
        seen = set()
        for idx in candidate_idx:
            if idx in seen:
                continue
            seen.add(idx)
            info = PairwiseReferenceJudge._mcs_difference(
                query,
                records[idx],
            )
            if info is None:
                continue
            fraction, atoms, query_fragments, ref_fragments = info
            if fraction < min_mcs_fraction:
                continue
            if not query_fragments and not ref_fragments:
                continue
            candidates.append(
                (
                    -fraction,
                    -tanimoto(query.morgan, records[idx].morgan),
                    idx,
                    atoms,
                    query_fragments,
                    ref_fragments,
                )
            )
        candidates.sort()
        lines = []
        for (
            negative_fraction,
            _negative_similarity,
            idx,
            atoms,
            query_fragments,
            ref_fragments,
        ) in candidates[:limit]:
            ref = records[idx]
            lines.append(
                f"  ref={idx}; label={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"molecule_similarity="
                f"{_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"mcs_atoms={atoms}/{max(query.mol.GetNumAtoms(), ref.mol.GetNumAtoms())}; "
                f"mcs_fraction={_fmt(-negative_fraction)}; "
                f"query_only_fragments={query_fragments or 'none'}; "
                f"reference_only_fragments={ref_fragments or 'none'}"
            )
        return "\n".join(lines) if lines else "  no informative local MCS analogs"

    @staticmethod
    def _one_fragment_cliff_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        candidate_idx: list[int],
        limit: int = 3,
        min_mcs_fraction: float = 0.80,
        require_zero_halogen_reference: bool = False,
    ) -> str:
        """Expose close analogs that differ by one local fragment.

        This is a hypothesis-generating view for activity cliffs.  The
        reference's measured class is the observed side of the change; the
        query is on the other side.  The LLM still decides whether the change
        is strong enough to transfer.
        """
        candidates = []
        seen = set()

        def has_halogen(fragments: list[str]) -> bool:
            return any(
                token in fragment
                for fragment in fragments
                for token in ("Cl", "Br", "F", "I")
            )

        for idx in candidate_idx:
            if idx in seen:
                continue
            seen.add(idx)
            if (
                require_zero_halogen_reference
                and PairwiseReferenceJudge._halogen_count(records[idx]) != 0
            ):
                continue
            info = PairwiseReferenceJudge._mcs_difference(
                query,
                records[idx],
            )
            if info is None:
                continue
            fraction, atoms, query_fragments, ref_fragments = info
            if fraction < min_mcs_fraction:
                continue
            if (len(query_fragments) == 1 and not ref_fragments):
                direction = "query_has_one_extra_fragment"
            elif (len(ref_fragments) == 1 and not query_fragments):
                direction = "reference_has_one_extra_fragment"
            elif len(query_fragments) == 1 and len(ref_fragments) == 1:
                direction = "one_fragment_replacement"
            else:
                continue
            if not has_halogen(query_fragments + ref_fragments):
                continue
            candidates.append(
                (
                    -fraction,
                    -tanimoto(query.morgan, records[idx].morgan),
                    idx,
                    atoms,
                    query_fragments,
                    ref_fragments,
                    direction,
                )
            )
        candidates.sort()
        lines = []
        for (
            negative_fraction,
            _negative_similarity,
            idx,
            atoms,
            query_fragments,
            ref_fragments,
            direction,
        ) in candidates[:limit]:
            ref = records[idx]
            same_scaffold = bool(query.scaffold) and ref.scaffold == query.scaffold
            lines.append(
                f"  ref={idx}; measured_class={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"molecule_similarity="
                f"{_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"mcs_atoms={atoms}/"
                f"{max(query.mol.GetNumAtoms(), ref.mol.GetNumAtoms())}; "
                f"mcs_fraction={_fmt(-negative_fraction)}; "
                f"same_murcko_scaffold={same_scaffold}; "
                f"reference_scaffold={ref.scaffold or '(acyclic)'}; "
                f"one_fragment_direction={direction}; "
                f"query_only_fragments={query_fragments or 'none'}; "
                f"reference_only_fragments={ref_fragments or 'none'}"
            )
        return "\n".join(lines) if lines else "  no one-fragment analog"

    def build_halogen_cliff_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        candidate_idx: list[int],
        context_records: list[MoleculeRecord] | None = None,
    ) -> list[dict] | None:
        """Focused local prompt for a one-halogen activity cliff."""
        evidence = self._one_fragment_cliff_evidence(
            records[query_idx],
            records,
            candidate_idx,
        )
        if evidence.startswith("  no "):
            return None
        query = records[query_idx]
        context_records = context_records or records
        same_halogen_lines = []
        if "query_has_one_extra_fragment" in evidence:
            query_halogens = sum(
                atom.GetSymbol() in {"F", "Cl", "Br", "I"}
                for atom in query.mol.GetAtoms()
            )
            same_halogen = []
            for idx in range(len(context_records)):
                if idx == query_idx:
                    continue
                ref = context_records[idx]
                ref_halogens = sum(
                    atom.GetSymbol() in {"F", "Cl", "Br", "I"}
                    for atom in ref.mol.GetAtoms()
                )
                if ref_halogens != query_halogens:
                    continue
                if tanimoto(query.morgan, ref.morgan) < 0.5:
                    continue
                info = self._mcs_difference(query, ref)
                if info is None:
                    continue
                fraction, atoms, query_fragments, ref_fragments = info
                same_halogen.append(
                    (
                        -fraction,
                        -tanimoto(query.morgan, ref.morgan),
                        idx,
                        atoms,
                        fraction,
                        query_fragments,
                        ref_fragments,
                    )
                )
            same_halogen.sort()
            for (
                _negative_fraction,
                _negative_similarity,
                idx,
                atoms,
                fraction,
                query_fragments,
                ref_fragments,
            ) in same_halogen[:4]:
                ref = context_records[idx]
                same_scaffold = (
                    bool(query.scaffold) and ref.scaffold == query.scaffold
                )
                same_halogen_lines.append(
                    f"  ref={idx}; label={ref.label}; "
                    f"pChEMBL={_fmt(ref.pchembl)}; "
                    f"molecule_similarity="
                    f"{_fmt(tanimoto(query.morgan, ref.morgan))}; "
                    f"mcs_atoms={atoms}/"
                    f"{max(query.mol.GetNumAtoms(), ref.mol.GetNumAtoms())}; "
                    f"mcs_fraction={_fmt(fraction)}; "
                    f"same_murcko_scaffold={same_scaffold}; "
                    f"reference_scaffold={ref.scaffold or '(acyclic)'}; "
                    f"query_only_fragments={query_fragments or 'none'}; "
                    f"reference_only_fragments={ref_fragments or 'none'}"
                )
        same_halogen_block = (
            "\nSAME-HALOGEN REFERENCES (training references only; context)\n"
            "These references have the same total halogen count as the test. "
            "A row with same_murcko_scaffold=false belongs to a different "
            "series and is not counter-evidence for this local change.\n"
            + "\n".join(same_halogen_lines)
            if same_halogen_lines
            else ""
        )
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        system = (
            "You are a medicinal chemist analyzing a one-halogen activity "
            "cliff. Use only the closest measured local analog(s) and the "
            "test's structural change. Do not use global class prevalence or "
            "drug-likeness as the decision rule. The reference is on the "
            "measured side of the change; the test is on the other side. "
            "Decide whether that local change is likely to flip activity. "
            "Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
element_counts: {self._element_signature(query)}
functional_groups: {self._functional_signature(query)}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

LOCAL HALOGEN-CLIFF EVIDENCE (training references only)
{evidence}
{same_halogen_block}

QUESTION
The closest measured reference differs from the test by one halogen-
containing local fragment. Do not copy the reference's class directly:
the test is on the opposite side of that change. Use the measured class,
the fragment direction, and chemical SAR to decide whether the change is
likely to flip activity. If the evidence does not support a direction,
return "Uncertain".
If SAME-HALOGEN REFERENCES are shown, use their measured class to resolve
whether the test's halogen count is tolerated, but only when the reference
shares the test's scaffold/local context (same_murcko_scaffold=true). Do not
use a different-scaffold halogen analog to erase the local cliff.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "decisive_reference": "reference index",
  "local_change": "one sentence describing the halogen change",
  "counter_evidence": "strongest reason the other class might fit",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_halogen_deletion_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
    ) -> list[dict] | None:
        """Focused view for an ambiguous halogen deletion within one scaffold.

        This is used when the closest same-scaffold reference has more
        halogens than the test.  The reference's measured class is on the
        more-halogenated side; the LLM must decide whether the deletion flips
        or retains that class.  Scaffold rigidity and shape are explicit
        evidence.
        """
        query = records[query_idx]
        if not query.scaffold:
            return None
        same_scaffold = [
            idx
            for idx in train_idx
            if records[idx].scaffold == query.scaffold
        ]
        if not same_scaffold:
            return None
        ordered = sorted(
            same_scaffold,
            key=lambda idx: (-tanimoto(query.morgan, records[idx].morgan), idx),
        )
        query_halogens = self._halogen_count(query)
        closest = ordered[0]
        if query_halogens >= self._halogen_count(records[closest]):
            return None
        reference_lines = []
        for idx in ordered:
            ref = records[idx]
            reference_lines.append(
                f"  ref={idx}; label={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"halogens={self._halogen_count(ref)}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}; "
                f"rings[{self._ring_signature(ref)}]; "
                f"fraction_csp3="
                f"{_fmt(ref.descriptors.get('FractionCSP3'))}; "
                f"aromatic_rings="
                f"{_fmt(ref.descriptors.get('NumAromaticRings'))}; "
                f"aliphatic_rings="
                f"{_fmt(ref.descriptors.get('NumAliphaticRings'))}; "
                f"functional_groups[{self._functional_signature(ref)}]; "
                f"sidechains[{self._sidechain_signature(ref)}]"
            )
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        system = (
            "You are a medicinal chemist assessing a local halogen SAR change. "
            "Use only measured same-scaffold references, the local substitution "
            "pattern, and scaffold shape. Do not use global class prevalence or "
            "drug-likeness as the decision rule. Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold}
halogens: {query_halogens}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

SAME-SCAFFOLD TRAINING REFERENCES
{chr(10).join(reference_lines) if reference_lines else '  none'}

QUESTION
The test has fewer halogens than the closest same-scaffold reference
(ref={closest}; measured_class={records[closest].label}). The reference's class
is on the more-halogenated side. Do not simply copy that class. Decide whether
the halogen deletion is likely to flip the class or retain it.
Explicitly consider scaffold rigidity and shape: a simple flexible
biaryl/benzophenone often depends more on halogen substitution for potency,
so a one-halogen deletion is more likely to flip the closest reference's
class; a rigid fused/spiro polycyclic scaffold may retain its class after one
halogen deletion. Use the measured same-scaffold analogs, local substitution
pattern, and the shape descriptors; override this prior only when the local
pattern gives a clear reason. Return active, inactive, or Uncertain.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "scaffold_type": "one sentence describing flexibility/rigidity",
  "halogen_change_interpretation": "one sentence",
  "decisive_reference": "reference index",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_stereo_context_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        limit: int = 6,
    ) -> list[dict] | None:
        """Focused R/S view using only measured matched stereoisomer pairs."""
        query = records[query_idx]
        query_key = Chem.MolToSmiles(query.mol, isomericSmiles=False)
        query_isomer = Chem.MolToSmiles(query.mol, isomericSmiles=True)
        query_sidechains = self._sidechain_signature(query)

        def terminal_similarity(ref: MoleculeRecord) -> float:
            return self._terminal_similarity(query, ref)

        exact_active = [
            idx
            for idx in train_idx
            if records[idx].label == "active"
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=False
            )
            == query_key
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=True
            )
            != query_isomer
        ]
        groups: dict[str, list[int]] = {}
        for idx in train_idx:
            key = Chem.MolToSmiles(records[idx].mol, isomericSmiles=False)
            groups.setdefault(key, []).append(idx)
        pairs = []
        for key, members in groups.items():
            active = [idx for idx in members if records[idx].label == "active"]
            inactive = [
                idx for idx in members if records[idx].label == "inactive"
            ]
            for a in active:
                for i in inactive:
                    if Chem.MolToSmiles(
                        records[a].mol, isomericSmiles=True
                    ) == Chem.MolToSmiles(
                        records[i].mol, isomericSmiles=True
                    ):
                        continue
                    proximity = max(
                        tanimoto(query.morgan, records[a].morgan),
                        tanimoto(query.morgan, records[i].morgan),
                    )
                    terminal = max(
                        terminal_similarity(records[a]),
                        terminal_similarity(records[i]),
                    )
                    exact = key == query_key
                    pairs.append(
                        (exact, proximity, terminal, a, i)
                    )
        pairs.sort(key=lambda item: (-int(item[0]), -item[1], -item[2], item[3], item[4]))
        if not exact_active and not pairs:
            return None

        exact_lines = []
        for idx in exact_active:
            ref = records[idx]
            exact_lines.append(
                f"  ref={idx}; active opposite enantiomer; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"stereo={self._stereo_signature(ref)}; "
                f"sidechains[{self._sidechain_signature(ref)}]; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}"
            )
        pair_lines = []
        for pair_id, (exact, proximity, terminal, a, i) in enumerate(
            pairs[:limit]
        ):
            active = records[a]
            inactive = records[i]
            pair_lines.append(
                f"  pair={pair_id}; constitution_match="
                f"{exact}; active_ref={a}; "
                f"pChEMBL={_fmt(active.pchembl)}; "
                f"stereo={self._stereo_signature(active)}; "
                f"terminal_similarity="
                f"{_fmt(terminal_similarity(active))}; "
                f"scaffold_match="
                f"{bool(query.scaffold) and active.scaffold == query.scaffold}; "
                f"sidechains[{self._sidechain_signature(active)}] | "
                f"inactive_ref={i}; pChEMBL={_fmt(inactive.pchembl)}; "
                f"stereo={self._stereo_signature(inactive)}; "
                f"terminal_similarity="
                f"{_fmt(terminal_similarity(inactive))}; "
                f"scaffold_match="
                f"{bool(query.scaffold) and inactive.scaffold == query.scaffold}; "
                f"sidechains[{self._sidechain_signature(inactive)}] | "
                f"query_proximity={_fmt(proximity)}"
            )
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        system = (
            "You are a medicinal chemist resolving a stereochemical activity "
            "question. Use measured R/S pairs and terminal-substituent context. "
            "Do not apply a global R/S rule and do not copy an opposite "
            "enantiomer's class. Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
stereochemistry: {self._stereo_signature(query)}
chiral_signature: {self._cip_signature(query)}
element_counts: {self._element_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {query_sidechains}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

EXACT OPPOSITE ACTIVE REFERENCE(S)
{chr(10).join(exact_lines) if exact_lines else '  none'}

MEASURED R/S MATCHED PAIRS (training references only)
{chr(10).join(pair_lines) if pair_lines else '  none'}

QUESTION
The test may be the opposite configuration of an active reference. Do not
copy that active reference's class. Find the measured R/S pair whose terminal
substituent class and scaffold context are closest to the test. If the
opposite-stereochemistry member of that analogous pair is inactive, choose
inactive; if it is active, choose active. A pair whose terminal group differs
substantially is weak evidence and must not override the broader scaffold
context. Do not infer a global R/S rule. If no analogous pair resolves the
direction, return Uncertain.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "decisive_pair": "pair id or reference index",
  "terminal_class_match": "one sentence",
  "stereo_direction": "one sentence",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_stereo_gate_pair_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
    ) -> list[dict] | None:
        """Focused gate for an exact opposite active enantiomer.

        The comparison is deliberately limited to one active exact
        constitution and one inactive terminal-class reference.  The LLM
        decides whether the terminal context makes the opposite
        stereochemistry analogous; it is not given a global R/S rule.
        """
        query = records[query_idx]
        query_key = Chem.MolToSmiles(query.mol, isomericSmiles=False)
        query_isomer = Chem.MolToSmiles(query.mol, isomericSmiles=True)
        exact_active = [
            idx
            for idx in train_idx
            if records[idx].label == "active"
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=False
            )
            == query_key
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=True
            )
            != query_isomer
        ]
        if not exact_active:
            return None
        active_ref = max(
            exact_active,
            key=lambda idx: (tanimoto(query.morgan, records[idx].morgan), -idx),
        )
        query_sidechains = self._sidechain_signature(query)
        inactive = [
            idx for idx in train_idx if records[idx].label == "inactive"
        ]
        if not inactive:
            return None
        inactive_ref = max(
            inactive,
            key=lambda idx: (
                bool(query.scaffold) and records[idx].scaffold == query.scaffold,
                self._terminal_similarity(query, records[idx]),
                tanimoto(query.morgan, records[idx].morgan),
                -idx,
            ),
        )
        active = records[active_ref]
        inactive_record = records[inactive_ref]
        terminal_similarity = self._terminal_similarity(query, inactive_record)
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        system = (
            "You are resolving a stereochemical activity gate. The test is the "
            "opposite configuration of an active reference, so its class must "
            "not be copied directly. Compare the test's terminal substituent "
            "class with the closest inactive reference. If that inactive "
            "reference is a close terminal-class analog, choose inactive; if "
            "its terminal class differs substantially, choose active. Do not "
            "apply a global R/S rule. Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
stereochemistry: {self._stereo_signature(query)}
chiral_signature: {self._cip_signature(query)}
element_counts: {self._element_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {query_sidechains}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

EXACT OPPOSITE ACTIVE REFERENCE
ref={active_ref}; active; pChEMBL={_fmt(active.pchembl)};
similarity={_fmt(tanimoto(query.morgan, active.morgan))};
stereo={self._stereo_signature(active)};
same_scaffold={bool(query.scaffold) and active.scaffold == query.scaffold};
sidechains[{self._sidechain_signature(active)}];
SMILES={Chem.MolToSmiles(active.mol, isomericSmiles=True)}

CLOSEST INACTIVE REFERENCE FOR TERMINAL-CLASS COMPARISON
ref={inactive_ref}; inactive; pChEMBL={_fmt(inactive_record.pchembl)};
similarity={_fmt(tanimoto(query.morgan, inactive_record.morgan))};
terminal_similarity={_fmt(terminal_similarity)};
same_scaffold={bool(query.scaffold) and inactive_record.scaffold == query.scaffold};
stereo={self._stereo_signature(inactive_record)};
sidechains[{self._sidechain_signature(inactive_record)}];
SMILES={Chem.MolToSmiles(inactive_record.mol, isomericSmiles=True)}

QUESTION
The test is the opposite enantiomer of the exact active reference. Decide
whether the closest inactive reference is a genuine terminal-class analog
that justifies transferring the inactive class, or whether its terminal
group differs enough that the exact active scaffold should remain active.
Compare the full terminal substituent. Treat benzyl/aryl-methyl analogs with
different aryl substituents (for example Me versus OMe) as the same terminal
class. Treat a different N-alkyl chain length or a different aryl ring type
(for example benzene versus thiophene) as a substantial difference.
Do not use a global R/S rule.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "terminal_class_match": "one sentence",
  "decisive_reference": "active or inactive reference index",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _sidechain_neighbors(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 8,
    ) -> str:
        """Rank training analogs by Murcko sidechain string similarity."""
        query_sidechains = PairwiseReferenceJudge._sidechain_signature(query)
        candidates = []
        for idx in train_idx:
            ref = records[idx]
            sidechains = PairwiseReferenceJudge._sidechain_signature(ref)
            ratio = SequenceMatcher(
                None, query_sidechains, sidechains
            ).ratio()
            candidates.append(
                (
                    ratio,
                    tanimoto(query.morgan, ref.morgan),
                    idx,
                    sidechains,
                )
            )
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        lines = [f"  query_sidechains={query_sidechains}"]
        for ratio, similarity, idx, sidechains in candidates[:limit]:
            ref = records[idx]
            lines.append(
                f"  ref={idx}; sidechain_similarity={_fmt(ratio)}; "
                f"molecule_similarity={_fmt(similarity)}; "
                f"label={ref.label}; pChEMBL={_fmt(ref.pchembl)}; "
                f"sidechains={sidechains}"
            )
        return "\n".join(lines)

    @staticmethod
    def _local_regression_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
    ) -> str:
        """Small-k potency interpolation using only training measurements.

        This is supporting evidence for the LLM, not a class rule.  The
        nearest-neighbor sets are fixed a priori (1 descriptor neighbor,
        2 MACCS neighbors, 2 Morgan neighbors) rather than tuned per task.
        """
        measured = [idx for idx in train_idx if records[idx].pchembl is not None]
        if len(measured) < 2:
            return "  not enough measured training references for interpolation"
        descriptor_names = sorted(query.descriptors)
        descriptor_all = np.asarray(
            [
                [records[idx].descriptors[name] for name in descriptor_names]
                for idx in measured
            ],
            dtype=float,
        )
        descriptor_query = np.asarray(
            [query.descriptors[name] for name in descriptor_names],
            dtype=float,
        )
        maccs_all = np.asarray(
            [np.asarray(records[idx].maccs, dtype=int) for idx in measured]
        )
        maccs_query = np.asarray(query.maccs, dtype=int)
        morgan_all = np.asarray(
            [np.asarray(records[idx].morgan, dtype=int) for idx in measured]
        )
        morgan_query = np.asarray(query.morgan, dtype=int)
        views = (
            ("descriptor_k1", descriptor_all, descriptor_query, 1, True),
            ("maccs_k2", maccs_all, maccs_query, 2, False),
            ("morgan_k2", morgan_all, morgan_query, 2, False),
        )
        lines = []
        estimates = []
        for name, train_x, query_x, k, scale in views:
            if scale:
                scaler = StandardScaler().fit(train_x)
                train_x = scaler.transform(train_x)
                query_x = scaler.transform(query_x.reshape(1, -1))
            else:
                query_x = query_x.reshape(1, -1)
            n_neighbors = min(k, len(measured))
            model = KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights="distance",
                metric="euclidean",
            )
            model.fit(train_x, [records[idx].pchembl for idx in measured])
            estimate = float(model.predict(query_x)[0])
            neighbor_positions = model.kneighbors(
                query_x, n_neighbors=n_neighbors, return_distance=False
            )[0]
            neighbors = [measured[int(pos)] for pos in neighbor_positions]
            estimates.append(estimate)
            neighbor_text = ", ".join(
                f"{idx}:pChEMBL={_fmt(records[idx].pchembl)}"
                for idx in neighbors
            )
            values = [records[idx].pchembl for idx in neighbors]
            spread = (
                float(max(values) - min(values))
                if len(values) > 1
                else 0.0
            )
            lines.append(
                f"  {name}: estimate={_fmt(estimate)}; "
                f"neighbor_spread={_fmt(spread)}; neighbors=[{neighbor_text}]"
            )
        lines.append(
            f"  view_mean: estimate={_fmt(float(np.mean(estimates)))}"
        )
        return "\n".join(lines)

    def build_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        active_ref: int,
        inactive_ref: int,
        pair_score: float,
        train_idx: list[int] | None = None,
        active_side: str = "A",
    ) -> list[dict]:
        query = records[query_idx]
        a = records[active_ref]
        i = records[inactive_ref]
        if active_side == "A":
            side_a, side_b = a, i
        else:
            side_a, side_b = i, a
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )

        def ref_block(letter: str, ref: MoleculeRecord) -> str:
            props = "\n".join(
                f"  {name}={_fmt(ref.descriptors[name])} "
                f"(delta_vs_test={_fmt(ref.descriptors[name] - query.descriptors[name])})"
                for name in ref.descriptors
            )
            same_constitution = Chem.MolToSmiles(
                ref.mol, isomericSmiles=False
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=False)
            same_isomer = Chem.MolToSmiles(
                ref.mol, isomericSmiles=True
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=True)
            heavy_atom_delta = abs(
                ref.descriptors["HeavyAtomCount"]
                - query.descriptors["HeavyAtomCount"]
            )
            auxiliary_line = (
                f"auxiliary_measurements: "
                f"{describe_auxiliary(dataset, ref.auxiliary)}\n"
                if self.include_auxiliary
                else ""
            )
            return (
                f"REFERENCE {letter}\n"
                f"supplied_label: {ref.label}\n"
                f"measured_pchembl: {_fmt(ref.pchembl)}\n"
                f"{auxiliary_line}"
                f"SMILES: {Chem.MolToSmiles(ref.mol, isomericSmiles=True)}\n"
                f"Murcko_scaffold: {ref.scaffold or '(acyclic)'}\n"
                f"test_similarity={_fmt(tanimoto(query.morgan, ref.morgan))}\n"
                f"test_relation: constitution_match={same_constitution}, "
                f"isomeric_match={same_isomer}\n"
                f"heavy_atom_delta={_fmt(heavy_atom_delta)}\n"
                f"element_counts: {self._element_signature(ref)}\n"
                f"ring_composition: {self._ring_signature(ref)}\n"
                f"functional_groups: {self._functional_signature(ref)}\n"
                f"sidechain_fragments: {self._sidechain_signature(ref)}\n"
                f"stereochemistry: {self._stereo_signature(ref)}\n"
                f"properties:\n{props}"
            )

        prior_block = ""
        if self.include_class_prior and train_idx:
            counts = Counter(records[idx].label for idx in train_idx)
            prior_block = (
                "\nTRAINING PRIOR\n"
                f"active={counts['active']}, inactive={counts['inactive']}. "
                "This is a weak calibration prior, not a substitute for local "
                "structural evidence. Do not infer activity from general "
                "drug-likeness, a known target class, or a basic amine alone; "
                "those claims must be supported by this pair.\n"
            )

        structural_block = ""
        if self.include_structural_differences:
            structural_block = (
                "\nSTRUCTURAL DIFFERENCES (descriptive, not a decision rule)\n"
                f"element_counts(test): {self._element_signature(query)}\n"
                f"element_counts(A): {self._element_signature(side_a)}\n"
                f"element_counts(B): {self._element_signature(side_b)}\n"
                f"ring_composition(test): {self._ring_signature(query)}\n"
                f"ring_composition(A): {self._ring_signature(side_a)}\n"
                f"ring_composition(B): {self._ring_signature(side_b)}\n"
                f"stereochemistry(test): {self._stereo_signature(query)}\n"
                "MACCS patterns differing between A and B:\n"
                f"{self._maccs_differences(query, side_a, side_b)}\n"
            )

        system = (
            "You are a medicinal chemist comparing a test compound with two "
            "measured reference compounds, one active and one inactive. Your job "
            "is not to pick the more attractive class; it is to judge which "
            "reference's measured potency the test is more likely to resemble. "
            "Use the structural difference, stereochemistry, and measured "
            "pChEMBL values. Treat the supplied labels as measured evidence, "
            "not as a recommendation to favor the active class. "
            "Return only the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}
{prior_block}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
Continuous target: withheld; do not assume it.
element_counts: {self._element_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
stereochemistry: {self._stereo_signature(query)}
{query_auxiliary_line}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

PAIR (selection score {_fmt(pair_score)}; structural pair similarity is not a label)
{ref_block('A', side_a)}

{ref_block('B', side_b)}
{structural_block}

QUESTION
Which reference is the test more likely to resemble in measured potency?
Consider the smallest structural change, the shared scaffold/terminal group,
the element/ring differences, stereochemistry, and the measured pChEMBL
values. Do not choose the active reference merely because it is active or
because the compound class is generally associated with the target. If the
pair does not isolate a relevant change for this test, choose "Uncertain"
rather than forcing a vote; otherwise choose the closer reference even when
the structural change is imperfect. A reference with isomeric_match=False is
not an exact stereochemical match, even when constitution_match=True.

OUTPUT (JSON only)
{{
  "choice": "A" or "B" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "pchembl_estimate": estimated test pChEMBL or null,
  "smallest_structural_difference": "one sentence",
  "why_this_pair_is_relevant": "one sentence",
  "counter_evidence": "strongest reason the other reference might be closer",
  "rationale": "2-4 sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_adjudication_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        pairs: list[tuple[int, int, float]],
        choices: list[PairChoice],
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        counts = Counter(records[idx].label for idx in train_idx)
        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )
        pair_lines = []
        for pair_id, ((active_ref, inactive_ref, score), choice) in enumerate(
            zip(pairs, choices)
        ):
            active = records[active_ref]
            inactive = records[inactive_ref]
            parsed = choice.parsed or {}
            pair_lines.append(
                "\n".join(
                    (
                        f"PAIR {pair_id} (selection score {_fmt(score)})",
                        f"A active: {Chem.MolToSmiles(active.mol, isomericSmiles=True)}",
                        f"  pChEMBL={_fmt(active.pchembl)}",
                        f"B inactive: {Chem.MolToSmiles(inactive.mol, isomericSmiles=True)}",
                        f"  pChEMBL={_fmt(inactive.pchembl)}",
                        f"pair judgment={choice.choice} "
                        f"(confidence {_fmt(choice.confidence)})",
                        f"pair rationale={parsed.get('rationale', '')}",
                        f"counter_evidence={parsed.get('counter_evidence', '')}",
                    )
                )
            )
        system = (
            "You are the final adjudicator for a molecular activity "
            "classification. You receive several active/inactive reference "
            "comparisons that were already judged independently. Decide the "
            "test compound's class from the measured analog evidence. Do not "
            "default to active, and do not use a single structural feature as "
            "a hard rule. Return only the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
stereochemistry: {self._stereo_signature(query)}
{query_auxiliary_line}
Continuous target: withheld.
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

TRAINING PRIOR
active={counts['active']}, inactive={counts['inactive']}. This is only a
calibration prior, not a substitute for the pair evidence.

PAIRWISE EVIDENCE
{chr(10).join(pair_lines)}

QUESTION
Should the test compound be classified active or inactive? Resolve conflicts
by identifying which reference pair is most relevant to the test's actual
structural change, not by counting how often the word active appears. Give a
decisive class; do not return Uncertain.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive",
  "confidence": 0.0 to 1.0,
  "decisive_evidence": "the single most relevant structural/potency comparison",
  "counter_evidence": "strongest reason for the other class",
  "rationale": "2-4 sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_panel_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        active_panel: list[int],
        inactive_panel: list[int],
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        counts = Counter(records[idx].label for idx in train_idx)
        query_functional_signature = self._functional_signature(query)
        functional_support = sum(
            self._functional_signature(records[idx])
            == query_functional_signature
            for idx in active_panel + inactive_panel
        )
        use_functional_groups = (
            self.include_functional_groups
            and (
                not self.functional_gate
                or functional_support <= self.functional_max_support
            )
        )
        use_bond_signature = self.include_bond_signature and use_functional_groups
        key_descriptors = (
            "MolWt",
            "MolLogP",
            "TPSA",
            "NumHDonors",
            "NumHAcceptors",
            "NumRotatableBonds",
            "RingCount",
            "NumAromaticRings",
            "NumAliphaticRings",
            "FractionCSP3",
            "HeavyAtomCount",
            "NumHeteroatoms",
            "qed",
        )

        def panel_line(ref: MoleculeRecord) -> str:
            props = ", ".join(
                f"{name}={_fmt(ref.descriptors[name])}"
                for name in key_descriptors
            )
            auxiliary_text = (
                f"aux[{describe_auxiliary(dataset, ref.auxiliary)}]; "
                if self.include_auxiliary
                else ""
            )
            topology_text = (
                f"topology[{self._topology_signature(ref)}]; "
                if self.include_topology
                else ""
            )
            functional_text = (
                f"functional_groups[{self._functional_signature(ref)}]; "
                if use_functional_groups and self.functional_refs
                else ""
            )
            bond_text = (
                f"bonds[{self._bond_signature(ref)}]; "
                if use_bond_signature and self.functional_refs
                else ""
            )
            sidechain_text = (
                f"sidechains[{self._sidechain_signature(ref)}]; "
                if use_sidechain_evidence
                else ""
            )
            return (
                f"- {ref.label}: pChEMBL={_fmt(ref.pchembl)}; "
                f"{auxiliary_text}"
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"constitution_match="
                f"{Chem.MolToSmiles(ref.mol, isomericSmiles=False) == Chem.MolToSmiles(query.mol, isomericSmiles=False)}; "
                f"isomeric_match="
                f"{Chem.MolToSmiles(ref.mol, isomericSmiles=True) == Chem.MolToSmiles(query.mol, isomericSmiles=True)}; "
                f"heavy_atom_delta="
                f"{_fmt(abs(ref.descriptors['HeavyAtomCount'] - query.descriptors['HeavyAtomCount']))}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}; "
                f"elements[{self._element_signature(ref)}]; "
                f"rings[{self._ring_signature(ref)}]; "
                f"{functional_text}"
                f"{sidechain_text}"
                f"{bond_text}"
                f"stereo[{self._stereo_signature(ref)}]; "
                f"{topology_text}{props}"
            )

        one_fragment_cliff_text = (
            self._one_fragment_cliff_evidence(
                query,
                records,
                active_panel + inactive_panel,
                require_zero_halogen_reference=True,
            )
            if self.include_one_fragment_cliff
            else ""
        )

        if self.include_local_evidence:
            exact_block = f"""
EXACT-CONSTITUTION REFERENCES (training references only)
An isomeric_match=False entry is the same constitution with a different
stereochemical assignment; it is not an exact analog for potency transfer.
{self._exact_constitution_evidence(query, records, train_idx)}
"""
            local_block = f"""
LOCAL MATCHED-PAIR EVIDENCE (training references only; not a vote)
Each line is an active/inactive pair ranked by pair similarity, proximity to
the test, shared scaffold, and the size of the structural difference. The
direction of a pair is descriptive; use the pair whose difference best matches
the test's local structural change.
{self._matched_pair_evidence(query, records, train_idx, include_topology=self.include_topology)}
"""
            transfer_block = f"""
ANALOGOUS STEREOCHEMICAL TRANSFER (training references only)
Related constitution pairs are weaker than an exact TEST_CONSTITUTION_MATCH.
Use them only when the test's terminal substituent class is analogous. The
query_matches_* flags compare CIP signatures; they are evidence, not a rule.
Compare query_proximity with the similarity of the exact-constitution
reference(s). If the analogous pair is substantially less similar to the test
(for example, 0.65 versus an exact-reference similarity of 1.00), the stereo
transfer is weak and must not override the exact/local panel evidence.
{self._stereochemical_transfer(query, records, train_idx)}
"""
            question_block = """Use this decision order:
1. If an exact TEST_CONSTITUTION_MATCH or a local matched pair isolates the
   test's actual substituent/linker/stereochemical change, start from that
   local evidence.
2. If an analogous stereochemical pair is the closest local evidence and the
   test's stereo signature matches one member, use that transfer cautiously;
   do not assume opposite stereochemistry is tolerated. If the transfer pair
   is much less similar to the test than an exact-constitution reference, do
   not let the analogous pair override the exact reference's local context.
3. Only then use the broader class-consistent prevalence contrast.
Name the most consistent structural or property contrast that separates the
active references from the inactive references. Then decide whether the test
lies on the active or inactive side of the selected local contrast. If the
panel does not contain a meaningful contrast for this test, return
"Uncertain". If an exact TEST_CONSTITUTION_MATCH is present, treat it as
strong local evidence and explain why it does or does not override the broader
class contrast. Do not let a feature shared by both classes override a
label-flipping local change.
When constitution_match=True but isomeric_match=False, the reference is an
enantiomer/relative stereoisomer, not an exact match.
RELATED_CONSTITUTION lines are weaker: use them only when the test's terminal
substituent class is analogous, and do not transfer a stereochemical rule
across a major terminal-group change such as thiophene versus methoxybenzyl.
"""
        else:
            exact_block = ""
            local_block = ""
            transfer_block = ""
            question_block = """First name the most consistent structural or property contrast that
separates the active references from the inactive references. Then decide
whether the test lies on the active or inactive side of that contrast. If the
panel does not contain a meaningful contrast for this test, return
"Uncertain". If an exact TEST_CONSTITUTION_MATCH is present, treat it as
strong local evidence and explain why it does or does not override the broader
class contrast.
When constitution_match=True but isomeric_match=False, the reference is an
enantiomer/relative stereoisomer, not an exact match.
RELATED_CONSTITUTION lines are weaker: use them only when the test's terminal
substituent class is analogous, and do not transfer a stereochemical rule
across a major terminal-group change such as thiophene versus methoxybenzyl.
"""
        question_block += """
When SAME-SCAFFOLD MEASURED REFERENCES are present, compare the test with the
closest rows first. A different-scaffold reference should not override a
clear same-scaffold measured analog merely because of a broad prevalence
trend; explain any disagreement explicitly.
"""
        use_sidechain_evidence = (
            self.include_sidechain_evidence
            and self._sidechain_fragment_count(query)
            >= self.sidechain_min_fragments
        )
        if use_sidechain_evidence:
            question_block += """
When a SIDECHAIN NEAREST NEIGHBORS table is present, compare the test's exact
Murcko sidechain fragments with those references. A close sidechain with a
measured pChEMBL below 7.0 is stronger local evidence than a broader
size/lipophilicity trend. Do not treat an extended substituent as active
merely because it is larger; use the closest measured sidechain values.
"""
        if self.include_local_analogs:
            question_block += """
When a LOCAL MCS ANALOG DIFFERENCES table is present, inspect the closest
rows first. A reference that differs by one local fragment is more relevant
than a broad series contrast, but the fragment's presence alone does not
determine active/inactive. Use the measured label/pChEMBL direction of the
closest local comparison, and check whether another close row reverses it.
"""
        if self.include_stereo_transfer:
            question_block += """
When STEREOCHEMICAL ANALOG TRANSFER is present, explicitly compare the test's
stereochemistry with the exact-constitution reference and with the analogous
measured R/S pairs. The exact-constitution reference is the strongest local
comparison, but an opposite enantiomer must not be copied directly; estimate
the direction from the closest analogous pair and do not generalize one R/S
rule to a different terminal substituent.
"""
        if (
            self.include_one_fragment_cliff
            and not one_fragment_cliff_text.startswith("  no ")
        ):
            question_block += """
When ONE-FRAGMENT HALOGEN ACTIVITY-CLIFF EVIDENCE is present, identify the
closest row and state the exact halogen-containing fragment that differs.
The reference's measured class is evidence for its side of that local change;
do not silently copy that class to the test. Treat the test as the opposite
side of the change unless another measured reference with the test's halogen
pattern and the same local scaffold/terminal context supports the reference's
class. A reference with same_murcko_scaffold=false is not counter-evidence
merely because it contains the same number of halogens: it may belong to a
different chemical series. A halogen-count change can be an activity cliff,
so do not dismiss it as a minor property difference.
"""
        if self._has_opposite_exact_reference(query, records, train_idx):
            question_block += """
STEREOCHEMICAL CAUTION: the closest exact-constitution reference is an
opposite enantiomer, not an exact match. Do not transfer its activity
directly. Estimate the potency gap from analogous matched stereoisomer pairs
and apply that gap; if the active enantiomer is only slightly above the 7.0
threshold, the opposite enantiomer may fall below it. A different terminal
substituent class can change the gap, so do not apply one R/S rule globally.
"""

        if self.include_local_regression:
            regression_block = f"""
LOCAL POTENCY INTERPOLATION (training references only; supporting evidence)
These are fixed small-k regression estimates from measured training pChEMBL
values. They are not target labels and must not be thresholded mechanically.
Use them only as a consistency check against the structural comparison, and
explain any disagreement.
{self._local_regression_evidence(query, records, train_idx)}
"""
        else:
            regression_block = ""

        if self.include_key_pairs:
            key_pairs_block = f"""
KEY LOCAL PAIRS (top three; descriptive evidence, not a vote)
{self._matched_pair_evidence(query, records, train_idx, limit=3, include_topology=self.include_topology)}
"""
        else:
            key_pairs_block = ""

        if use_sidechain_evidence:
            sidechain_block = f"""
SIDECHAIN NEAREST NEIGHBORS (training references only)
These references are ranked by similarity of their Murcko-core substituent
fragments, not by overall molecule similarity. Use the measured pChEMBL values
of the closest sidechains to judge whether the test's exact substituent is
closer to the active or inactive local series.
{self._sidechain_neighbors(query, records, train_idx)}
"""
        else:
            sidechain_block = ""

        if self.include_local_analogs:
            local_analog_block = f"""
LOCAL MCS ANALOG DIFFERENCES (training references only; descriptive evidence)
Each row aligns the test and one retrieved reference on their maximum common
substructure. `query_only_fragments` are present in the test but absent from
that reference; `reference_only_fragments` are present in the reference but
absent from the test. A one-fragment difference is local evidence, not a
standalone class rule: use the reference's measured label and pChEMBL, and
compare the same local change across the other rows.
{self._local_analog_evidence(query, records, active_panel + inactive_panel)}
"""
        else:
            local_analog_block = ""

        if self.include_stereo_transfer:
            stereo_transfer_block = f"""
STEREOCHEMICAL ANALOG TRANSFER (training references only)
The first block marks same-constitution references to the test; an
isomeric_match=False reference is the opposite enantiomer and is not an exact
analog. The second block lists measured active/inactive pairs with the same
constitution but opposite stereochemistry. Compare the query's CIP signature
with both members, and use the closest analogous pair only as local evidence.
Do not apply a global R/S rule.
EXACT-CONSTITUTION REFERENCES
{self._exact_constitution_evidence(query, records, train_idx)}
ANALOGOUS R/S MATCHED PAIRS
{self._stereochemical_transfer(query, records, train_idx, limit=5)}
"""
        else:
            stereo_transfer_block = ""

        if (
            self.include_one_fragment_cliff
            and not one_fragment_cliff_text.startswith("  no ")
        ):
            one_fragment_cliff_block = f"""
ONE-FRAGMENT HALOGEN ACTIVITY-CLIFF EVIDENCE (training references only)
Each row is a very close analog whose MCS differs from the test by one
halogen-containing fragment. The measured reference is on one side of that
change; the test is on the other side. This is a local hypothesis, not a
global rule.
{one_fragment_cliff_text}
"""
        else:
            one_fragment_cliff_block = ""

        same_scaffold_block = f"""
SAME-SCAFFOLD MEASURED REFERENCES (training references only)
These references share the test's exact Murcko scaffold. Use them before a
broad class-prevalence contrast. A different-scaffold reference is weaker
local evidence unless the structural change it isolates is explicit.
{self._same_scaffold_neighbors(query, records, train_idx)}
"""

        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )
        query_topology_line = (
            f"topology: {self._topology_signature(query)}\n"
            if self.include_topology
            else ""
        )
        query_sidechain_line = (
            f"sidechain_fragments: {self._sidechain_signature(query)}\n"
            if use_sidechain_evidence
            else ""
        )
        query_functional_line = (
            f"functional_groups: {query_functional_signature}\n"
            if use_functional_groups
            else ""
        )
        query_bond_line = (
            f"bonds: {self._bond_signature(query)}\n"
            if use_bond_signature
            else ""
        )
        auxiliary_block = (
            """
AUXILIARY ASSAYS
Values labeled auxiliary_measurements are measured in other assays. They are
not the target class and may reflect selectivity or a different receptor or
isoform. Use them only as supporting structural/property evidence; do not
apply the target 7.0 threshold to them mechanically.
"""
            if self.include_auxiliary
            else ""
        )
        topology_question = (
            """
Before deciding, explicitly compare aryl_linker_atoms and
terminal_heterocycle_attachment for the test and the closest references. A
one-atom linker change or an ortho/meta/para change can flip local activity;
do not treat it as a negligible property difference. If a matched pair
isolates such a change, use its measured direction even when the test's exact
combination is absent from the panel. Likewise, if a single terminal
substituent change (for example H versus OMe) flips a matched pair, do not
override it merely because the substituent is small or polar.
"""
            if self.include_topology
            else ""
        )
        system = (
            "You are a medicinal chemist performing a class-contrast analysis. "
            "The active and inactive panels share a chemical series. Identify "
            "the structural/property direction that separates the two measured "
            "classes, then place the test compound on that direction. Do not "
            "choose active because there are more active references or because "
            "the test is drug-like. When local matched pairs are available, "
            "give them priority over a broad prevalence contrast. Return only "
            "the requested JSON object. Auxiliary assays are non-target "
            "measurements; use them as supporting evidence, never as the "
            "target label. A local regression estimate is a numerical "
            "consistency check, not a final classification rule. A single "
            "local terminal-substituent change that flips a matched pair is "
            "stronger evidence than a broad prevalence trend."
        )
        if self.include_topology:
            system += (
                " Explicitly compare the linker topology and terminal "
                "heterocycle attachment when they differ between local "
                "analogs."
            )
        if not self.include_auxiliary:
            system = system.replace(
                " Auxiliary assays are non-target measurements; use them as "
                "supporting evidence, never as the target label.",
                "",
            )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
{query_functional_line}
{query_sidechain_line}
{query_bond_line}
stereochemistry: {self._stereo_signature(query)}
{query_topology_line}
chiral_signature: {self._cip_signature(query)}
{query_auxiliary_line}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

TRAINING PRIOR
active={counts['active']}, inactive={counts['inactive']}. This is only a
calibration prior; the class contrast below is the primary evidence.

{auxiliary_block}

{exact_block}

NEAREST ACTIVE REFERENCES
{chr(10).join(panel_line(records[i]) for i in active_panel) or '- none'}

NEAREST INACTIVE REFERENCES
{chr(10).join(panel_line(records[i]) for i in inactive_panel) or '- none'}

{same_scaffold_block}

CLASS-CONSISTENT STRUCTURAL FEATURES (training references only)
These are descriptive prevalence differences, not a decision rule. The test
value is shown as 0/1.
{self._class_contrast_features(query, records, train_idx)}

{regression_block}

{key_pairs_block}

{local_block}

{sidechain_block}

{local_analog_block}

{stereo_transfer_block}

{one_fragment_cliff_block}

STEREOCHEMICAL MATCHED PAIRS (training references only)
Compounds with identical non-isomeric constitution but opposite measured
classes. Use these as local stereochemical evidence when the test has the same
constitution. Only a line marked TEST_CONSTITUTION_MATCH is directly
applicable. RELATED_CONSTITUTION lines are context only and must not change
the class; when there is no TEST_CONSTITUTION_MATCH, use the non-stereochemical
scaffold/series contrast instead of inferring a class from R/S alone.
{self._stereochemical_matched_pairs(query, records, train_idx)}

{transfer_block}

QUESTION
{question_block}
{topology_question}
When measured pChEMBL values are available, estimate the test pChEMBL by local
interpolation and use the 7.0 threshold as a calibration check; do not invent
a value when the panel has no measurements. Keep the rationale under 120
words.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "pchembl_estimate": estimated test pChEMBL or null,
  "class_contrast": "one sentence naming the active-vs-inactive direction",
  "test_position": "one sentence locating the test on that direction",
  "counter_evidence": "strongest reason the other class might fit",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_local_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
    ) -> list[dict]:
        """Prompt centered only on local matched pairs, without global prevalence."""
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        counts = Counter(records[idx].label for idx in train_idx)
        query_topology_line = (
            f"topology: {self._topology_signature(query)}\n"
            if self.include_topology
            else ""
        )
        system = (
            "You are a medicinal chemist performing a local matched-pair "
            "analysis. Use the measured active/inactive pairs closest to the "
            "test. Do not use global class prevalence, drug-likeness, or a "
            "single shared substructure as a decision rule. If no local pair "
            "isolates a relevant change, say Uncertain. Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
bonds: {self._bond_signature(query)}
stereochemistry: {self._stereo_signature(query)}
{query_topology_line}
chiral_signature: {self._cip_signature(query)}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

TRAINING PRIOR (weak calibration only)
active={counts['active']}, inactive={counts['inactive']}

EXACT-CONSTITUTION REFERENCES
{self._exact_constitution_evidence(query, records, train_idx)}

LOCAL MATCHED PAIRS (ranked by pair similarity and test proximity)
Each pair has one active and one inactive member. The pair direction is
measured evidence, not a vote. Select the pair whose structural difference
best matches the test's local relationship to the two members.
{self._matched_pair_evidence(query, records, train_idx, limit=6, include_topology=self.include_topology)}

QUESTION
Which local pair is most relevant to the test? Does the test resemble the
active or inactive member of that pair? Use the smallest structural change,
the shared scaffold/terminal group, stereochemistry, and measured pChEMBL.
Do not count pair directions or rely on broad class prevalence. If the test's
local change is not represented by any pair, return "Uncertain" rather than
forcing a class. When an exact-constitution reference is present but has a
different stereochemical assignment, do not treat it as an exact analog.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "decisive_pair": "LOCAL PAIR number or exact-constitution reference",
  "pchembl_estimate": estimated test pChEMBL or null,
  "local_change": "one sentence describing the decisive local change",
  "counter_evidence": "strongest reason the other class might fit",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_consensus_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        pairs: list[tuple[int, int, float]],
        pair_choices: list[PairChoice],
        panel_result: FinalChoice,
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        counts = Counter(records[idx].label for idx in train_idx)
        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )
        query_topology_line = (
            f"topology: {self._topology_signature(query)}\n"
            if self.include_topology
            else ""
        )
        pair_lines = []
        for pair_id, ((active_ref, inactive_ref, score), choice) in enumerate(
            zip(pairs, pair_choices)
        ):
            active = records[active_ref]
            inactive = records[inactive_ref]
            parsed = choice.parsed or {}
            same_constitution_a = Chem.MolToSmiles(
                active.mol, isomericSmiles=False
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=False)
            same_isomer_a = Chem.MolToSmiles(
                active.mol, isomericSmiles=True
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=True)
            same_constitution_b = Chem.MolToSmiles(
                inactive.mol, isomericSmiles=False
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=False)
            same_isomer_b = Chem.MolToSmiles(
                inactive.mol, isomericSmiles=True
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=True)
            heavy_delta_a = abs(
                active.descriptors["HeavyAtomCount"]
                - query.descriptors["HeavyAtomCount"]
            )
            heavy_delta_b = abs(
                inactive.descriptors["HeavyAtomCount"]
                - query.descriptors["HeavyAtomCount"]
            )
            pair_lines.append(
                "\n".join(
                    (
                        f"PAIR {pair_id} (score {_fmt(score)})",
                        f"A active: {Chem.MolToSmiles(active.mol, isomericSmiles=True)} "
                        f"(pChEMBL {_fmt(active.pchembl)}; "
                        f"constitution_match={same_constitution_a}; "
                        f"isomeric_match={same_isomer_a}; "
                        f"heavy_atom_delta={_fmt(heavy_delta_a)})",
                        f"B inactive: {Chem.MolToSmiles(inactive.mol, isomericSmiles=True)} "
                        f"(pChEMBL {_fmt(inactive.pchembl)}; "
                        f"constitution_match={same_constitution_b}; "
                        f"isomeric_match={same_isomer_b}; "
                        f"heavy_atom_delta={_fmt(heavy_delta_b)})",
                        f"pair judgment={choice.choice} confidence={_fmt(choice.confidence)}",
                        f"pair rationale={parsed.get('rationale', '')}",
                        f"pair counter_evidence={parsed.get('counter_evidence', '')}",
                    )
                )
            )
        panel = panel_result.parsed or {}
        system = (
            "You are the final adjudicator for a molecular activity "
            "classification. Two independent reference-based analyses may "
            "disagree. Decide the class from the evidence, not by averaging "
            "votes. Prefer the analysis whose structural comparison is most "
            "local to the test, and explicitly resolve the conflict. Do not "
            "default to active. Return only the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
stereochemistry: {self._stereo_signature(query)}
{query_topology_line}{query_auxiliary_line}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

TRAINING PRIOR
active={counts['active']}, inactive={counts['inactive']}.

CLASS-CONSISTENT FEATURES
{self._class_contrast_features(query, records, train_idx)}

PANEL VIEW
choice={panel_result.label}; confidence={_fmt(panel_result.confidence)}
class_contrast={panel.get('class_contrast', '')}
test_position={panel.get('test_position', '')}
rationale={panel.get('rationale', '')}

PAIRWISE VIEWS
{chr(10).join(pair_lines)}

QUESTION
Resolve the disagreement. Decide whether the test is active or inactive.
Use the pair that isolates the test's actual structural change when it is
available; otherwise use the class-consistent panel contrast. Explain why the
rejected view is less local or less reliable. Return a decisive class.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive",
  "confidence": 0.0 to 1.0,
  "decisive_evidence": "one sentence",
  "why_rejected_view_is_weaker": "one sentence",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_stereo_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        pairs: list[tuple[int, int, float]],
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )
        query_topology_line = (
            f"topology: {self._topology_signature(query)}\n"
            if self.include_topology
            else ""
        )
        pair_lines = []
        for pair_id, (active_ref, inactive_ref, score) in enumerate(pairs):
            active = records[active_ref]
            inactive = records[inactive_ref]
            pair_lines.append(
                "\n".join(
                    (
                        f"PAIR {pair_id} (similarity {_fmt(score)})",
                        f"active: {Chem.MolToSmiles(active.mol, isomericSmiles=True)} "
                        f"pChEMBL={_fmt(active.pchembl)} "
                        f"stereo[{self._stereo_signature(active)}]",
                        f"inactive: {Chem.MolToSmiles(inactive.mol, isomericSmiles=True)} "
                        f"pChEMBL={_fmt(inactive.pchembl)} "
                        f"stereo[{self._stereo_signature(inactive)}]",
                    )
                )
            )
        system = (
            "You are a stereochemistry-focused medicinal chemist. Use matched "
            "active/inactive stereoisomer pairs to decide which measured "
            "configuration the test resembles. Do not use a pair when its "
            "terminal substituent is not analogous to the test. Return only "
            "the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
stereochemistry: {self._stereo_signature(query)}
element_counts: {self._element_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
{query_topology_line}{query_auxiliary_line}

MATCHED STEREOISOMER PAIRS (training references only)
{chr(10).join(pair_lines) if pair_lines else 'none'}

QUESTION
Choose the class whose stereochemical pattern the test matches in the closest
analogous pair. A pair with a different terminal substituent class is weak
evidence. If the pairs do not isolate the test's configuration, return
"Uncertain". Keep the rationale under 100 words.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "closest_pair": "pair number or none",
  "stereochemical_match": "one sentence",
  "rationale": "2-3 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_nearest_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        active_panel: list[int],
        inactive_panel: list[int],
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )
        query_topology_line = (
            f"topology: {self._topology_signature(query)}\n"
            if self.include_topology
            else ""
        )
        refs = active_panel + inactive_panel
        refs.sort(
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            )
        )

        def ref_line(idx: int) -> str:
            ref = records[idx]
            same_constitution = Chem.MolToSmiles(
                ref.mol, isomericSmiles=False
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=False)
            same_isomer = Chem.MolToSmiles(
                ref.mol, isomericSmiles=True
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=True)
            auxiliary_text = (
                f"auxiliary_measurements="
                f"{describe_auxiliary(dataset, ref.auxiliary)}; "
                if self.include_auxiliary
                else ""
            )
            topology_text = (
                f"topology[{self._topology_signature(ref)}]"
                if self.include_topology
                else ""
            )
            return (
                f"- {ref.label}; pChEMBL={_fmt(ref.pchembl)}; "
                f"{auxiliary_text}"
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"constitution_match={same_constitution}; "
                f"isomeric_match={same_isomer}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}; "
                f"stereo[{self._stereo_signature(ref)}]; "
                f"elements[{self._element_signature(ref)}]; "
                f"rings[{self._ring_signature(ref)}]; "
                f"functional_groups[{self._functional_signature(ref)}]; "
                f"sidechains[{self._sidechain_signature(ref)}]; "
                f"{topology_text}"
            )

        system = (
            "You are a medicinal chemist doing local potency interpolation. "
            "Use the measured pChEMBL values of the nearest analogs, not a "
            "generic activity-class prior. Do not infer activity from "
            "drug-likeness. Return only the requested JSON object."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
stereochemistry: {self._stereo_signature(query)}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
{query_topology_line}{query_auxiliary_line}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

NEAREST MEASURED REFERENCES
{chr(10).join(ref_line(idx) for idx in refs)}

QUESTION
Estimate the test compound's pChEMBL by local interpolation from the nearest
measured analogs. Then classify it using the task's 7.0 active threshold.
If a nearest reference has isomeric_match=False, do not treat it as an exact
stereochemical match. Explain which local structural change drives the
estimate. Keep the rationale under 120 words.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "pchembl_estimate": estimated test pChEMBL or null,
  "nearest_analog": "reference index/description",
  "local_change": "one sentence",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def build_potency_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        active_panel: list[int],
        inactive_panel: list[int],
    ) -> list[dict]:
        """Estimate potency from measured analogs without class labels.

        The LLM still makes the classification.  The view removes the
        active/inactive names from the evidence so the model must use the
        measured pChEMBL values and local structural changes rather than the
        class prevalence.
        """
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        query_topology_line = (
            f"topology: {self._topology_signature(query)}\n"
            if self.include_topology
            else ""
        )
        refs = active_panel + inactive_panel
        refs.sort(
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            )
        )

        def ref_line(idx: int) -> str:
            ref = records[idx]
            same_constitution = Chem.MolToSmiles(
                ref.mol, isomericSmiles=False
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=False)
            same_isomer = Chem.MolToSmiles(
                ref.mol, isomericSmiles=True
            ) == Chem.MolToSmiles(query.mol, isomericSmiles=True)
            topology_text = (
                f"topology[{self._topology_signature(ref)}]; "
                if self.include_topology
                else ""
            )
            return (
                f"- reference {idx}: measured_pchembl={_fmt(ref.pchembl)}; "
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"constitution_match={same_constitution}; "
                f"isomeric_match={same_isomer}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}; "
                f"scaffold={ref.scaffold or '(acyclic)'}; "
                f"elements[{self._element_signature(ref)}]; "
                f"rings[{self._ring_signature(ref)}]; "
                f"functional_groups[{self._functional_signature(ref)}]; "
                f"sidechains[{self._sidechain_signature(ref)}]; "
                f"stereo[{self._stereo_signature(ref)}]; "
                f"{topology_text}"
            )

        system = (
            "You are a medicinal chemist estimating measured potency from "
            "unlabeled analog measurements. Use local structural similarity "
            "and the measured pChEMBL values. Do not infer activity from "
            "drug-likeness or an assumed class prior. The supplied references "
            "do not include class labels; estimate the test pChEMBL and then "
            "classify it at the task's 7.0 threshold. Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
element_counts: {self._element_signature(query)}
ring_composition: {self._ring_signature(query)}
functional_groups: {self._functional_signature(query)}
sidechain_fragments: {self._sidechain_signature(query)}
stereochemistry: {self._stereo_signature(query)}
{query_topology_line}
Properties:
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in query.descriptors)}

NEAREST MEASURED REFERENCES (no class labels)
Each reference has a measured pChEMBL value. The task's active/inactive
threshold is 7.0. Similarity alone is not a potency estimate; identify the
local structural change that explains the measured values.
{chr(10).join(ref_line(idx) for idx in refs)}

QUESTION
Estimate the test compound's pChEMBL from the local analog series. Then
classify it as active if the estimate is above 7.0 and inactive if below.
If the references contain a matched structural change that reverses potency,
use that local change rather than a global average. If the evidence does not
isolate a reliable estimate, return "Uncertain". Explain the decisive local
change and keep the rationale under 120 words.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "pchembl_estimate": estimated test pChEMBL or null,
  "decisive_reference": "reference index/description",
  "local_change": "one sentence",
  "counter_evidence": "strongest reason the estimate could be wrong",
  "rationale": "2-4 concise sentences"
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def judge_panel(
        self,
        messages: list[dict],
        *,
        tag: str,
        force_decision: bool = False,
    ) -> FinalChoice:
        raw = ""
        last_error = None
        current = messages
        for attempt in range(2):
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_panel_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs)
                parsed = safe_parse_json(raw)
                if parsed is None:
                    last_error = "response was not valid JSON"
                elif parsed.get("choice") not in (*CLASSES, "Uncertain"):
                    last_error = f"invalid choice {parsed.get('choice')!r}"
                elif force_decision and parsed.get("choice") == "Uncertain":
                    last_error = (
                        "the answer was Uncertain, but this final panel "
                        "decision must be active or inactive"
                    )
                else:
                    try:
                        confidence = float(parsed.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        confidence = 0.0
                    confidence = max(0.0, min(1.0, confidence))
                    parsed["confidence"] = confidence
                    return FinalChoice(
                        label=str(parsed["choice"]),
                        confidence=confidence,
                        parsed=parsed,
                        raw_response=raw,
                        call=dict(getattr(self.llm, "last_call", None) or {}),
                        parsed_ok=True,
                    )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                current = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"The previous response was unusable: {last_error}. "
                            "Return the complete JSON object with choice active "
                            + (
                                "or inactive; do not return Uncertain."
                                if force_decision
                                else ", inactive, or Uncertain."
                            )
                        ),
                    },
                ]
        return FinalChoice(
            label="Inconclusive",
            confidence=0.0,
            parsed={},
            raw_response=raw,
            call=dict(getattr(self.llm, "last_call", None) or {}),
            parsed_ok=False,
            error=last_error,
        )

    def adjudicate(self, messages: list[dict], *, tag: str) -> FinalChoice:
        raw = ""
        last_error = None
        current = messages
        for attempt in range(2):
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_adjudicate_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs)
                parsed = safe_parse_json(raw)
                if parsed is None:
                    last_error = "response was not valid JSON"
                elif parsed.get("choice") not in CLASSES:
                    last_error = f"invalid choice {parsed.get('choice')!r}"
                else:
                    try:
                        confidence = float(parsed.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        confidence = 0.0
                    confidence = max(0.0, min(1.0, confidence))
                    parsed["confidence"] = confidence
                    return FinalChoice(
                        label=str(parsed["choice"]),
                        confidence=confidence,
                        parsed=parsed,
                        raw_response=raw,
                        call=dict(getattr(self.llm, "last_call", None) or {}),
                        parsed_ok=True,
                    )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                current = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"The previous response was unusable: {last_error}. "
                            "Return the complete JSON object with choice active "
                            "or inactive."
                        ),
                    },
                ]
        return FinalChoice(
            label="Inconclusive",
            confidence=0.0,
            parsed={},
            raw_response=raw,
            call=dict(getattr(self.llm, "last_call", None) or {}),
            parsed_ok=False,
            error=last_error,
        )

    def judge(
        self,
        messages: list[dict],
        *,
        pair_id: int,
        active_ref: int,
        inactive_ref: int,
        tag: str,
        active_side: str = "A",
    ) -> PairChoice:
        raw = ""
        last_error = None
        current = messages
        for attempt in range(2):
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
                elif parsed.get("choice") not in ("A", "B", "Uncertain"):
                    last_error = f"invalid choice {parsed.get('choice')!r}"
                else:
                    try:
                        confidence = float(parsed.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        confidence = 0.0
                    confidence = max(0.0, min(1.0, confidence))
                    parsed["confidence"] = confidence
                    return PairChoice(
                        pair_id=pair_id,
                        active_ref=active_ref,
                        inactive_ref=inactive_ref,
                        choice=str(parsed["choice"]),
                        confidence=confidence,
                        parsed=parsed,
                        raw_response=raw,
                        call=dict(getattr(self.llm, "last_call", None) or {}),
                        parsed_ok=True,
                        active_side=active_side,
                    )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                current = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"The previous response was unusable: {last_error}. "
                            "Return the complete JSON object with choice A, B, "
                            "or Uncertain."
                        ),
                    },
                ]
        return PairChoice(
            pair_id=pair_id,
            active_ref=active_ref,
            inactive_ref=inactive_ref,
            choice="Uncertain",
            confidence=0.0,
            parsed={},
            raw_response=raw,
            call=dict(getattr(self.llm, "last_call", None) or {}),
            parsed_ok=False,
            error=last_error,
            active_side=active_side,
        )

    @staticmethod
    def aggregate(choices: list[PairChoice]) -> tuple[str, float, dict]:
        weights = {cls: 0.0 for cls in CLASSES}
        counts = {cls: 0 for cls in CLASSES}
        for choice in choices:
            if not choice.parsed_ok:
                continue
            if choice.choice == "A":
                label = "active" if choice.active_side == "A" else "inactive"
            elif choice.choice == "B":
                label = "inactive" if choice.active_side == "A" else "active"
            else:
                continue
            weights[label] += max(choice.confidence, 1e-6)
            counts[label] += 1
        if not any(weights.values()) or weights["active"] == weights["inactive"]:
            return "Inconclusive", 0.0, {"weights": weights, "counts": counts}
        total = sum(weights.values())
        label = max(weights, key=weights.get)
        return label, weights[label] / total, {"weights": weights, "counts": counts}

    @staticmethod
    def no_llm_choice(
        records: list[MoleculeRecord],
        query_idx: int,
        active_ref: int,
        inactive_ref: int,
    ) -> str:
        query = records[query_idx]
        sim_a = tanimoto(query.morgan, records[active_ref].morgan)
        sim_i = tanimoto(query.morgan, records[inactive_ref].morgan)
        if sim_a == sim_i:
            return "Uncertain"
        return "A" if sim_a > sim_i else "B"

    @staticmethod
    def no_llm_pchembl_choice(
        records: list[MoleculeRecord],
        query_idx: int,
        active_ref: int,
        inactive_ref: int,
    ) -> tuple[str, float | None]:
        query = records[query_idx]
        a = records[active_ref]
        i = records[inactive_ref]
        if a.pchembl is None or i.pchembl is None:
            return PairwiseReferenceJudge.no_llm_choice(
                records, query_idx, active_ref, inactive_ref
            ), None
        sim_a = tanimoto(query.morgan, a.morgan)
        sim_i = tanimoto(query.morgan, i.morgan)
        denominator = sim_a + sim_i
        if denominator <= 0:
            return "Uncertain", None
        estimate = (sim_a * a.pchembl + sim_i * i.pchembl) / denominator
        return ("A" if estimate >= 7.0 else "B"), estimate

    @staticmethod
    def panel_controls(
        records: list[MoleculeRecord],
        query_idx: int,
        active_panel: list[int],
        inactive_panel: list[int],
    ) -> dict[str, Any]:
        """Compute label-free controls using exactly the displayed panel.

        These controls never alter the LLM label.  They make the panel
        ablation use the same retrieved evidence as the model.
        """
        query = records[query_idx]
        members = [
            (idx, records[idx].label, tanimoto(query.morgan, records[idx].morgan))
            for idx in active_panel + inactive_panel
        ]
        if not members:
            return {
                "nearest_label": "Inconclusive",
                "nearest_confidence": 0.0,
                "similarity_vote_label": "Inconclusive",
                "similarity_vote_confidence": 0.0,
                "pchembl_label": "Inconclusive",
                "pchembl_confidence": 0.0,
                "pchembl_estimate": None,
                "members": [],
            }

        best_similarity = max(similarity for _, _, similarity in members)
        nearest = [
            (idx, label)
            for idx, label, similarity in members
            if similarity == best_similarity
        ]
        nearest_labels = {label for _, label in nearest}
        if len(nearest_labels) == 1:
            nearest_label = next(iter(nearest_labels))
            nearest_confidence = 1.0
        else:
            nearest_label = "Inconclusive"
            nearest_confidence = 0.0

        weights = {label: 0.0 for label in CLASSES}
        for _, label, similarity in members:
            weights[label] += float(similarity)
        total = sum(weights.values())
        if total <= 0 or weights["active"] == weights["inactive"]:
            vote_label = "Inconclusive"
            vote_confidence = 0.0
        else:
            vote_label = max(weights, key=weights.get)
            vote_confidence = abs(
                weights["active"] - weights["inactive"]
            ) / total

        measured = [
            (similarity, records[idx].pchembl)
            for idx, _, similarity in members
            if records[idx].pchembl is not None
        ]
        pchembl_estimate = None
        if measured:
            measured_total = sum(similarity for similarity, _ in measured)
            if measured_total > 0:
                pchembl_estimate = float(
                    sum(similarity * value for similarity, value in measured)
                    / measured_total
                )
        if pchembl_estimate is None:
            pchembl_label = vote_label
            pchembl_confidence = vote_confidence
        elif pchembl_estimate == 7.0:
            pchembl_label = "Inconclusive"
            pchembl_confidence = 0.0
        else:
            pchembl_label = "active" if pchembl_estimate > 7.0 else "inactive"
            pchembl_confidence = min(abs(pchembl_estimate - 7.0), 1.0)

        return {
            "nearest_label": nearest_label,
            "nearest_confidence": nearest_confidence,
            "similarity_vote_label": vote_label,
            "similarity_vote_confidence": vote_confidence,
            "pchembl_label": pchembl_label,
            "pchembl_confidence": pchembl_confidence,
            "pchembl_estimate": pchembl_estimate,
            "members": [
                {
                    "index": int(idx),
                    "label": label,
                    "similarity": float(similarity),
                    "pchembl": records[idx].pchembl,
                }
                for idx, label, similarity in members
            ],
        }
