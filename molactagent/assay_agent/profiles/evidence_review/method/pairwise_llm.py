"""Pairwise reference judging for molecular activity classification."""

from __future__ import annotations

import json
import logging
import math
import random
import re
from collections import Counter, deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from rdkit import Chem
from rdkit.Chem import (
    AllChem,
    MACCSkeys,
    rdFMCS,
    rdFingerprintGenerator,
    rdMolDescriptors,
    rdRGroupDecomposition,
)
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from auxiliary_measurements import describe_auxiliary
from reference_llm import (
    CLASSES,
    LABEL_CUTOFFS,
    TASK_CONTEXT,
    MoleculeRecord,
    ReferenceLLMClassifier,
    _fmt,
    safe_parse_json,
    tanimoto,
)


ATOM_PAIR_GENERATOR = rdFingerprintGenerator.GetAtomPairGenerator(
    fpSize=2048,
    includeChirality=True,
    countSimulation=False,
    use2D=True,
)


@lru_cache(maxsize=8192)
def _atom_pair_fingerprint(canonical_smiles: str):
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise ValueError(f"Invalid canonical SMILES for AtomPair retrieval: {canonical_smiles}")
    return ATOM_PAIR_GENERATOR.GetFingerprint(mol)


def _pair_retrieval_fingerprint(record: MoleculeRecord, mode: str):
    if mode == "morgan":
        return record.morgan
    if mode == "atom-pair":
        return _atom_pair_fingerprint(record.canonical)
    if mode == "molformer-cosine":
        raise ValueError("Dense MoLFormer embeddings are not bit fingerprints.")
    raise ValueError(f"Unknown pair similarity representation: {mode!r}")


def _pair_retrieval_similarity(
    first: MoleculeRecord, second: MoleculeRecord, mode: str
) -> float:
    if mode == "molformer-cosine":
        first_embedding = first.retrieval_embedding
        second_embedding = second.retrieval_embedding
        if first_embedding is None or second_embedding is None:
            raise ValueError(
                "MoLFormer cosine retrieval requires an embedding for every molecule."
            )
        denominator = float(
            np.linalg.norm(first_embedding) * np.linalg.norm(second_embedding)
        )
        if denominator == 0.0:
            raise ValueError("MoLFormer cosine similarity is undefined for a zero vector.")
        return float(np.dot(first_embedding, second_embedding) / denominator)
    return tanimoto(
        _pair_retrieval_fingerprint(first, mode),
        _pair_retrieval_fingerprint(second, mode),
    )


def _molecule_graph_json(mol) -> str:
    """Serialize a molecule as a canonical-order, explicit atom/bond graph."""
    canonical_smiles = Chem.MolToSmiles(
        mol, canonical=True, isomericSmiles=True
    )
    canonical_mol = Chem.MolFromSmiles(canonical_smiles)
    if canonical_mol is None:
        raise ValueError("Could not canonicalize molecule for graph JSON.")
    Chem.AssignStereochemistry(canonical_mol, cleanIt=True, force=True)
    chiral_centers = dict(
        Chem.FindMolChiralCenters(
            canonical_mol,
            includeUnassigned=True,
            includeCIP=True,
            useLegacyImplementation=False,
        )
    )

    atoms = []
    for atom in canonical_mol.GetAtoms():
        item = {
            "id": f"a{atom.GetIdx()}",
            "element": atom.GetSymbol(),
            "aromatic": bool(atom.GetIsAromatic()),
            "formal_charge": int(atom.GetFormalCharge()),
            "attached_hydrogens": int(atom.GetTotalNumHs(includeNeighbors=True)),
        }
        isotope = int(atom.GetIsotope())
        if isotope:
            item["isotope"] = isotope
        if atom.GetIdx() in chiral_centers:
            item["tetrahedral_stereochemistry"] = chiral_centers[atom.GetIdx()]
        atoms.append(item)

    bonds = []
    for bond in canonical_mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        item = {
            "between": [f"a{begin}", f"a{end}"],
            "order": (
                1.5 if bond.GetIsAromatic() else float(bond.GetBondTypeAsDouble())
            ),
            "aromatic": bool(bond.GetIsAromatic()),
        }
        if bond.GetStereo() != Chem.BondStereo.STEREONONE:
            item["stereochemistry"] = bond.GetStereo().name
            stereo_atoms = list(bond.GetStereoAtoms())
            if stereo_atoms:
                item["stereo_defining_atoms"] = [
                    f"a{index}" for index in stereo_atoms
                ]
        bonds.append(item)

    graph = {"atoms": atoms, "bonds": bonds}
    return json.dumps(
        graph, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )


def _molecule_structure_line(mol, representation: str) -> str:
    if representation == "graph-json":
        return f"Atom/bond graph JSON: {_molecule_graph_json(mol)}"
    return f"SMILES: {Chem.MolToSmiles(mol, isomericSmiles=True)}"


def task_label_cutoff(dataset: str) -> float:
    """Use the documented task cutoff when frozen context supplies one."""
    return float(LABEL_CUTOFFS.get(dataset, 7.0))

FUNCTIONAL_PATTERNS = {
    "hydroxyl": "[OX2H]",
    "aryl_hydroxyl": "[c][OX2H]",
    "aliphatic_hydroxyl": "[CX4][OX2H]",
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
    "amine_methyl": "[NX3;!$(N-C=O)][CH3]",
    "tertiary_amine": "[NX3;!$(N-C=O);H0]",
    "aryl_exocyclic_alkene": "[c][CX3]=[CX3]",
    "aryl_methylene_carbocycle": "[c][CH2][C;R]",
}


def fit_activity_bit_weights(
    records: list[MoleculeRecord], train_idx: list[int]
) -> np.ndarray:
    """Fit bounded Morgan-bit retrieval weights from one outer training fold.

    Each bit receives weight ``1 + |p(active|bit) - p(inactive|bit)|`` with
    Laplace-smoothed class-conditional frequencies. The weight has no activity
    direction: it only changes how strongly a shared structural bit affects
    similarity. The caller must pass training references only.
    """
    if not train_idx:
        raise ValueError("Cannot fit activity weights without training references.")
    n_bits = records[train_idx[0]].retrieval_fingerprint.GetNumBits()
    counts = {label: np.zeros(n_bits, dtype=np.float64) for label in CLASSES}
    class_sizes = Counter()
    for idx in train_idx:
        record = records[idx]
        if record.label not in CLASSES:
            raise ValueError(f"Unexpected training label: {record.label!r}")
        class_sizes[record.label] += 1
        on_bits = np.fromiter(
            record.retrieval_fingerprint.GetOnBits(), dtype=np.int64
        )
        if on_bits.size:
            counts[record.label][on_bits] += 1.0
    if not class_sizes["active"] or not class_sizes["inactive"]:
        return np.ones(n_bits, dtype=np.float64)
    active_frequency = (counts["active"] + 1.0) / (
        class_sizes["active"] + 2.0
    )
    inactive_frequency = (counts["inactive"] + 1.0) / (
        class_sizes["inactive"] + 2.0
    )
    return 1.0 + np.abs(active_frequency - inactive_frequency)


def activity_weighted_tanimoto(a, b, weights: np.ndarray) -> float:
    """Weighted Jaccard similarity for binary Morgan fingerprints."""
    if a.GetNumBits() != b.GetNumBits() or a.GetNumBits() != len(weights):
        raise ValueError("Fingerprint and activity-weight dimensions differ.")
    a_bits = np.fromiter(a.GetOnBits(), dtype=np.int64)
    b_bits = np.fromiter(b.GetOnBits(), dtype=np.int64)
    shared = np.intersect1d(a_bits, b_bits, assume_unique=True)
    union = np.union1d(a_bits, b_bits)
    union_weight = float(np.sum(weights[union]))
    if union_weight <= 0.0:
        return 0.0
    return float(np.sum(weights[shared]) / union_weight)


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
class PointwiseStructureCard:
    reference_idx: int
    analogy_level: str
    shared_structural_features: str
    query_specific_changes: str
    reference_specific_changes: str
    comparison_limit: str
    confidence: float
    parsed: dict[str, Any]
    raw_response: str
    call: dict[str, Any]
    parsed_ok: bool
    error: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FinalChoice:
    label: str
    confidence: float
    parsed: dict[str, Any]
    raw_response: str
    call: dict[str, Any]
    parsed_ok: bool
    error: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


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
        pair_similarity_mode: str = "morgan",
        include_class_prior: bool = True,
        blind_assay_identity: bool = False,
        include_structural_differences: bool = True,
        include_local_evidence: bool = False,
        include_assay_cliff_context: bool = False,
        include_local_sar_landscape: bool = False,
        include_local_regression: bool = False,
        include_key_pairs: bool = False,
        include_topology: bool = False,
        local_pair_similarity_floor: float = 0.0,
        include_auxiliary: bool = False,
        include_sidechain_evidence: bool = False,
        sidechain_min_fragments: int = 4,
        include_local_analogs: bool = False,
        allow_local_analog_fallback: bool = False,
        include_stereo_transfer: bool = False,
        include_one_fragment_cliff: bool = False,
        include_assay_mmp_contrast_card: bool = False,
        include_functional_groups: bool = True,
        include_bond_signature: bool = True,
        functional_gate: bool = False,
        functional_max_support: int = 1,
        functional_refs: bool = True,
        include_linker_type: bool = True,
        include_same_scaffold_table: bool = True,
        include_constitutional_isomers: bool = False,
        strict_constitutional_isomers: bool = False,
        include_retrieval_consistency: bool = False,
        include_functional_group_neighbors: bool = False,
        include_pharmacophore_neighbors: bool = False,
        include_local_site_support: bool = False,
        assume_shared_series: bool = False,
        invariant_sidechain_neighbors: bool = False,
        include_class_contrast_features: bool = True,
        include_mms_series_evidence: bool = False,
        molecule_structure_format: str = "smiles",
        neutral_label_codes: bool = False,
    ):
        if molecule_structure_format not in {"smiles", "graph-json"}:
            raise ValueError(
                "molecule_structure_format must be 'smiles' or 'graph-json'."
            )
        self.llm = llm_client
        self.n_pairs = n_pairs
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_response_format = response_format
        self.pair_strategy = pair_strategy
        self.pair_similarity_mode = pair_similarity_mode
        self.include_class_prior = include_class_prior
        self.blind_assay_identity = blind_assay_identity
        self.include_structural_differences = include_structural_differences
        self.include_local_evidence = include_local_evidence
        self.include_assay_cliff_context = include_assay_cliff_context
        self.include_local_sar_landscape = include_local_sar_landscape
        self.include_local_regression = include_local_regression
        self.include_key_pairs = include_key_pairs
        self.include_topology = include_topology
        self.local_pair_similarity_floor = local_pair_similarity_floor
        self.include_auxiliary = include_auxiliary
        self.include_sidechain_evidence = include_sidechain_evidence
        self.sidechain_min_fragments = sidechain_min_fragments
        self.include_local_analogs = include_local_analogs
        self.allow_local_analog_fallback = allow_local_analog_fallback
        self.include_stereo_transfer = include_stereo_transfer
        self.include_one_fragment_cliff = include_one_fragment_cliff
        self.include_assay_mmp_contrast_card = include_assay_mmp_contrast_card
        self.include_functional_groups = include_functional_groups
        self.include_bond_signature = include_bond_signature
        self.functional_gate = functional_gate
        self.functional_max_support = functional_max_support
        self.functional_refs = functional_refs
        self.include_linker_type = include_linker_type
        self.include_same_scaffold_table = include_same_scaffold_table
        self.include_constitutional_isomers = include_constitutional_isomers
        self.strict_constitutional_isomers = strict_constitutional_isomers
        self.include_retrieval_consistency = include_retrieval_consistency
        self.assume_shared_series = assume_shared_series
        self.invariant_sidechain_neighbors = invariant_sidechain_neighbors
        self.include_class_contrast_features = include_class_contrast_features
        self.include_mms_series_evidence = include_mms_series_evidence
        self.molecule_structure_format = molecule_structure_format
        self.neutral_label_codes = neutral_label_codes
        self.include_functional_group_neighbors = (
            include_functional_group_neighbors
        )
        self.include_pharmacophore_neighbors = include_pharmacophore_neighbors
        self.include_local_site_support = include_local_site_support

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
        similarity_mode: str = "morgan",
    ) -> list[tuple[int, int, float]]:
        query = records[query_idx]
        dense_embedding_mode = similarity_mode == "molformer-cosine"
        if dense_embedding_mode and strategy != "query-balanced":
            raise ValueError(
                "MoLFormer retrieval currently requires the query-balanced "
                "same-assay support-pair strategy."
            )
        active = [i for i in train_idx if records[i].label == "active"]
        inactive = [i for i in train_idx if records[i].label == "inactive"]
        query_fp = (
            None
            if dense_embedding_mode
            else _pair_retrieval_fingerprint(query, similarity_mode)
        )
        q_bits = set() if query_fp is None else set(query_fp.GetOnBits())
        candidates = []
        for a in active:
            active_fp = (
                None
                if dense_embedding_mode
                else _pair_retrieval_fingerprint(records[a], similarity_mode)
            )
            sim_a = (
                _pair_retrieval_similarity(query, records[a], similarity_mode)
                if dense_embedding_mode
                else tanimoto(query_fp, active_fp)
            )
            a_bits = set() if active_fp is None else set(active_fp.GetOnBits())
            for i in inactive:
                inactive_fp = (
                    None
                    if dense_embedding_mode
                    else _pair_retrieval_fingerprint(records[i], similarity_mode)
                )
                sim_i = (
                    _pair_retrieval_similarity(query, records[i], similarity_mode)
                    if dense_embedding_mode
                    else tanimoto(query_fp, inactive_fp)
                )
                pair_sim = (
                    _pair_retrieval_similarity(
                        records[a], records[i], similarity_mode
                    )
                    if dense_embedding_mode
                    else tanimoto(active_fp, inactive_fp)
                )
                if strategy == "legacy":
                    score = 0.6 * pair_sim + 0.4 * 0.5 * (sim_a + sim_i)
                elif strategy == "query-balanced":
                    relevance_sum = sim_a + sim_i
                    score = (
                        2.0 * sim_a * sim_i / relevance_sum
                        if relevance_sum > 0.0
                        else 0.0
                    )
                else:
                    i_bits = (
                        set()
                        if inactive_fp is None
                        else set(inactive_fp.GetOnBits())
                    )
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
        if strategy == "contrast-dpp":
            candidate_pool = candidates[: max(1, 3 * n_pairs)]
            target_size = min(n_pairs, len(candidate_pool))
            if target_size:
                pool_size = len(candidate_pool)
                similarity = np.eye(pool_size, dtype=float)
                fingerprint_cache = {}

                def pair_fingerprint(index: int):
                    if index not in fingerprint_cache:
                        fingerprint_cache[index] = _pair_retrieval_fingerprint(
                            records[index], similarity_mode
                        )
                    return fingerprint_cache[index]

                for left in range(pool_size):
                    for right in range(left + 1, pool_size):
                        left_pair = candidate_pool[left]
                        right_pair = candidate_pool[right]
                        active_similarity = tanimoto(
                            pair_fingerprint(left_pair["a"]),
                            pair_fingerprint(right_pair["a"]),
                        )
                        inactive_similarity = tanimoto(
                            pair_fingerprint(left_pair["i"]),
                            pair_fingerprint(right_pair["i"]),
                        )
                        similarity[left, right] = similarity[right, left] = (
                            active_similarity + inactive_similarity
                        ) / 2.0

                min_eigenvalue = float(np.linalg.eigvalsh(similarity).min())
                similarity += np.eye(pool_size) * max(
                    0.0, -min_eigenvalue + 1e-10
                )
                qualities = np.asarray(
                    [max(float(item["score"]), 1e-8) for item in candidate_pool],
                    dtype=float,
                )
                dpp_kernel = qualities[:, None] * similarity * qualities[None, :]
                dpp_kernel += np.eye(pool_size) * 1e-12
                selected_positions = []
                remaining = set(range(pool_size))
                while len(selected_positions) < target_size:
                    best_position = None
                    best_gain = -np.inf
                    for position in sorted(remaining):
                        if not selected_positions:
                            schur_complement = dpp_kernel[position, position]
                        else:
                            selected_kernel = dpp_kernel[
                                np.ix_(selected_positions, selected_positions)
                            ]
                            cross = dpp_kernel[
                                np.ix_(selected_positions, [position])
                            ]
                            try:
                                schur_complement = dpp_kernel[position, position] - (
                                    cross.T @ np.linalg.solve(selected_kernel, cross)
                                )[0, 0]
                            except np.linalg.LinAlgError:
                                continue
                        gain = float(np.log(max(float(schur_complement), 1e-300)))
                        if gain > best_gain:
                            best_position, best_gain = position, gain
                    if best_position is None:
                        raise RuntimeError("DPP selection could not add a pair.")
                    selected_positions.append(best_position)
                    remaining.remove(best_position)
                selected = [candidate_pool[position] for position in selected_positions]
        elif strategy == "contrast-disjoint":
            used_active = set()
            used_inactive = set()
            for candidate in candidates:
                if (
                    candidate["a"] in used_active
                    or candidate["i"] in used_inactive
                ):
                    continue
                selected.append(candidate)
                used_active.add(candidate["a"])
                used_inactive.add(candidate["i"])
                if len(selected) == n_pairs:
                    break
        else:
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

    def build_reference_selection_prompt(
        self,
        records: list[MoleculeRecord],
        query_idx: int,
        candidate_pairs: list[tuple[int, int, float]],
        *,
        n_selected: int,
    ) -> tuple[list[dict], list[int]]:
        """Build a direction-blind, structure-only retrieval prompt.

        Candidate pairs come from the outer training fold. Their classes are
        used by the caller to form cross-class contrasts, but neither class
        direction nor potency is exposed here. The returned index map links
        displayed candidate IDs back to the caller's pair list.
        """
        if not candidate_pairs:
            raise ValueError("Reference selection needs a non-empty candidate pool.")
        if n_selected < 1 or n_selected > len(candidate_pairs):
            raise ValueError("Requested reference-pair count is outside the candidate pool.")

        query = records[query_idx]
        display_to_candidate = list(range(len(candidate_pairs)))
        random.Random(1_000_003 * query_idx + len(candidate_pairs)).shuffle(
            display_to_candidate
        )
        cards = []
        for display_id, candidate_index in enumerate(display_to_candidate, start=1):
            left_idx, right_idx, _score = candidate_pairs[candidate_index]
            if (display_id + query_idx) % 2:
                left_idx, right_idx = right_idx, left_idx
            left = records[left_idx]
            right = records[right_idx]
            sim_left = _pair_retrieval_similarity(
                query, left, self.pair_similarity_mode
            )
            sim_right = _pair_retrieval_similarity(
                query, right, self.pair_similarity_mode
            )
            pair_similarity = _pair_retrieval_similarity(
                left, right, self.pair_similarity_mode
            )
            cards.append(
                "\n".join(
                    (
                        f"[CANDIDATE PAIR {display_id}]",
                        f"A SMILES: {Chem.MolToSmiles(left.mol, isomericSmiles=True)}",
                        f"A scaffold: {left.scaffold or '(acyclic)'}",
                        f"A functional groups: {self._functional_signature(left)}",
                        f"A sidechains: {self._sidechain_signature(left)}",
                        f"A query retrieval similarity: {_fmt(sim_left)}",
                        f"B SMILES: {Chem.MolToSmiles(right.mol, isomericSmiles=True)}",
                        f"B scaffold: {right.scaffold or '(acyclic)'}",
                        f"B functional groups: {self._functional_signature(right)}",
                        f"B sidechains: {self._sidechain_signature(right)}",
                        f"B query retrieval similarity: {_fmt(sim_right)}",
                        f"A/B retrieval similarity: {_fmt(pair_similarity)}",
                        f"A shares query Murcko scaffold: {bool(query.scaffold and left.scaffold == query.scaffold)}",
                        f"B shares query Murcko scaffold: {bool(query.scaffold and right.scaffold == query.scaffold)}",
                    )
                )
            )

        system = (
            "You are a chemical reference-retrieval agent. Select structural "
            "comparisons only; you are not predicting biological activity. "
            "The candidate structures come from one assay's training fold, "
            "but labels and measurements have intentionally been withheld. "
            "Do not infer or guess which structure is active, and do not use "
            "pretrained target or activity associations. Return JSON only."
        )
        user = f"""QUERY STRUCTURE
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
Functional groups: {self._functional_signature(query)}
Sidechains: {self._sidechain_signature(query)}

ANONYMOUS STRUCTURE COMPARISONS
The A/B sides are randomized. Candidate IDs are shuffled. Similarity values
describe structure only. No class, potency, assay name, or activity direction
is shown.
{chr(10).join(cards)}

TASK
Select exactly {n_selected} candidate pair IDs that offer the clearest and
most chemically relevant structural comparisons to the query. Prefer explicit
shared cores and interpretable local changes; avoid choosing several pairs
that are merely duplicate views of the same reference structures. The later
decision stage will receive the verified same-assay outcomes. Do not classify
the query now.

OUTPUT (JSON only)
{{
  "selected_pair_ids": [1, 2],
  "reasons": {{"1": "short structural reason", "2": "short structural reason"}}
}}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ], display_to_candidate

    def select_reference_pairs(
        self,
        records: list[MoleculeRecord],
        query_idx: int,
        candidate_pairs: list[tuple[int, int, float]],
        *,
        n_selected: int,
        tag: str,
    ) -> dict[str, Any]:
        """Ask the LLM to choose structural contrasts before labels are shown.

        An invalid or failed selection is recorded as a failure. The caller
        must not silently substitute the numeric ranking as an LLM result.
        """
        messages, display_to_candidate = self.build_reference_selection_prompt(
            records,
            query_idx,
            candidate_pairs,
            n_selected=n_selected,
        )
        current = messages
        attempts = []
        raw = ""
        last_error = None
        last_call = {}
        for attempt in range(2):
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_reference_selection_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs) or ""
                last_call = dict(getattr(self.llm, "last_call", None) or {})
                parsed = safe_parse_json(raw)
                if last_call.get("truncated") or last_call.get("finish_reason") == "length":
                    last_error = "reference-selection response was truncated"
                elif parsed is None:
                    last_error = "reference-selection response was not valid JSON"
                else:
                    ids = parsed.get("selected_pair_ids")
                    if not isinstance(ids, list) or any(
                        isinstance(value, bool) or not isinstance(value, int)
                        for value in ids
                    ):
                        last_error = "selected_pair_ids must be a list of integer IDs"
                    elif len(ids) != n_selected or len(set(ids)) != n_selected:
                        last_error = f"selection must contain {n_selected} distinct candidate IDs"
                    elif any(value < 1 or value > len(display_to_candidate) for value in ids):
                        last_error = "selection contains an unknown candidate ID"
                    else:
                        selected_indices = [display_to_candidate[value - 1] for value in ids]
                        attempts.append(
                            {"call": last_call, "accepted": True, "error": None}
                        )
                        return {
                            "parsed_ok": True,
                            "selected_pair_ids": ids,
                            "selected_candidate_indices": selected_indices,
                            "parsed": parsed,
                            "raw_response": raw,
                            "call": last_call,
                            "attempts": attempts,
                            "messages": messages,
                            "display_to_candidate": display_to_candidate,
                            "error": None,
                        }
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                last_call = dict(getattr(self.llm, "last_call", None) or {})

            attempts.append(
                {"call": last_call, "accepted": False, "error": last_error}
            )
            if attempt == 0:
                current = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"The selection was unusable: {last_error}. Return "
                            f"exactly {n_selected} distinct integer candidate IDs "
                            "within the listed range, in one JSON object."
                        ),
                    },
                ]
        return {
            "parsed_ok": False,
            "selected_pair_ids": [],
            "selected_candidate_indices": [],
            "parsed": {},
            "raw_response": raw,
            "call": last_call,
            "attempts": attempts,
            "messages": messages,
            "display_to_candidate": display_to_candidate,
            "error": last_error,
        }

    @staticmethod
    def select_panel(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        n_per_class: int = 4,
        similarity_fn: Callable[[Any, Any], float] | None = None,
        record_similarity_fn: Callable[[MoleculeRecord, MoleculeRecord], float]
        | None = None,
    ) -> tuple[list[int], list[int]]:
        query = records[query_idx]
        similarity = similarity_fn or tanimoto

        def score(reference: MoleculeRecord) -> float:
            if record_similarity_fn is not None:
                return record_similarity_fn(query, reference)
            return similarity(
                query.retrieval_fingerprint,
                reference.retrieval_fingerprint,
            )

        active = sorted(
            (i for i in train_idx if records[i].label == "active"),
            key=lambda i: (
                -score(records[i]),
                i,
            ),
        )
        inactive = sorted(
            (i for i in train_idx if records[i].label == "inactive"),
            key=lambda i: (
                -score(records[i]),
                i,
            ),
        )
        return active[:n_per_class], inactive[:n_per_class]

    @staticmethod
    def select_boundary_potency_panel(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        n_per_class: int = 8,
        similarity_fn: Callable[[Any, Any], float] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Prioritize measured references closest to the fixed task cutoff.

        Ranking uses only training-fold structures and assay measurements.
        The resulting prompt keeps potency hidden; it remains panel evidence
        for an LLM decision rather than a numerical classification rule.
        """
        query = records[query_idx]
        similarity = similarity_fn or tanimoto

        def score(reference: MoleculeRecord) -> float:
            if not np.isfinite(reference.pchembl):
                return -float("inf")
            similarity_value = similarity(
                query.retrieval_fingerprint,
                reference.retrieval_fingerprint,
            )
            boundary_distance = abs(reference.pchembl - 7.0)
            return 0.60 * similarity_value - 0.40 * boundary_distance

        active = sorted(
            (
                idx
                for idx in train_idx
                if records[idx].label == "active"
                and np.isfinite(records[idx].pchembl)
            ),
            key=lambda idx: (-score(records[idx]), idx),
        )
        inactive = sorted(
            (
                idx
                for idx in train_idx
                if records[idx].label == "inactive"
                and np.isfinite(records[idx].pchembl)
            ),
            key=lambda idx: (-score(records[idx]), idx),
        )
        return active[:n_per_class], inactive[:n_per_class]

    @staticmethod
    def select_mmr_panel(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        n_per_class: int = 4,
        similarity_fn: Callable[[Any, Any], float] | None = None,
        relevance_weight: float = 0.8,
    ) -> tuple[list[int], list[int]]:
        """Select relevant references while reducing within-class redundancy.

        Query relevance uses the configured retrieval similarity. Redundancy
        uses Morgan radius-2 Tanimoto between references. This changes only
        which same-assay examples are shown; the LLM remains the classifier.
        """
        if not 0.0 < relevance_weight <= 1.0:
            raise ValueError("MMR relevance_weight must be in (0, 1].")
        query = records[query_idx]
        relevance_similarity = similarity_fn or tanimoto
        selected_by_class = []
        for label in CLASSES:
            remaining = [idx for idx in train_idx if records[idx].label == label]
            selected: list[int] = []
            while remaining and len(selected) < n_per_class:
                def rank(idx: int) -> tuple[float, float, int]:
                    relevance = relevance_similarity(
                        query.retrieval_fingerprint,
                        records[idx].retrieval_fingerprint,
                    )
                    redundancy = max(
                        (
                            tanimoto(records[idx].morgan, records[prior].morgan)
                            for prior in selected
                        ),
                        default=0.0,
                    )
                    score = (
                        relevance_weight * relevance
                        - (1.0 - relevance_weight) * redundancy
                    )
                    return score, relevance, -idx

                chosen = max(remaining, key=rank)
                selected.append(chosen)
                remaining.remove(chosen)
            selected_by_class.append(selected)
        return selected_by_class[0], selected_by_class[1]

    @staticmethod
    def select_locality_panel(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        n_per_class: int = 6,
    ) -> tuple[list[int], list[int]]:
        """Retain class-balanced references within the query's local scaffold.

        A training reference is local when it either shares the Murcko scaffold
        or has a sidechain multiset overlap with the query.  This is retrieval
        evidence only; it does not determine the class label.
        """
        query = records[query_idx]

        def fragments(signature: str) -> Counter:
            if signature in {"none", "unavailable"}:
                return Counter()
            return Counter(signature.split(" | "))

        query_fragments = fragments(
            PairwiseReferenceJudge._sidechain_signature(query)
        )

        def locality_score(ref: MoleculeRecord) -> float:
            shared_scaffold = (
                bool(query.scaffold) and ref.scaffold == query.scaffold
            )
            reference_fragments = fragments(
                PairwiseReferenceJudge._sidechain_signature(ref)
            )
            overlap = sum(
                (query_fragments & reference_fragments).values()
            )
            total = sum((query_fragments | reference_fragments).values())
            fragment_similarity = overlap / total if total else 0.0
            tanimoto_similarity = tanimoto(query.morgan, ref.morgan)
            return (
                0.45 * float(shared_scaffold)
                + 0.30 * fragment_similarity
                + 0.25 * tanimoto_similarity
            )

        active = sorted(
            (
                idx
                for idx in train_idx
                if records[idx].label == "active"
                and locality_score(records[idx]) > 0.25
            ),
            key=lambda idx: (-locality_score(records[idx]), idx),
        )
        inactive = sorted(
            (
                idx
                for idx in train_idx
                if records[idx].label == "inactive"
                and locality_score(records[idx]) > 0.25
            ),
            key=lambda idx: (-locality_score(records[idx]), idx),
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
    def assay_terminal_halogen_mmp_cards(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        selected_reference_indices: list[int],
    ) -> list[dict[str, Any]]:
        """Describe exact one-terminal-halogen changes within the selected panel.

        Only structures and measured labels from the current task's selected
        outer-training references are used. The query label is never consulted.
        A card describes a structural relation; it does not assign a class.
        """
        halogens = {9, 17, 35, 53}

        def canonical_isomeric(mol: Any) -> str:
            return Chem.MolToSmiles(
                mol, canonical=True, isomericSmiles=True
            )

        def remove_terminal_halogen(mol: Any) -> list[tuple[str, str]]:
            variants = []
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() not in halogens or atom.GetDegree() != 1:
                    continue
                if atom.GetNeighbors()[0].GetAtomicNum() in halogens:
                    continue
                symbol = atom.GetSymbol()
                editable = Chem.RWMol(mol)
                editable.RemoveAtom(atom.GetIdx())
                try:
                    variant = editable.GetMol()
                    Chem.SanitizeMol(variant)
                    variants.append((symbol, canonical_isomeric(variant)))
                except Exception:
                    continue
            return variants

        query_smiles = canonical_isomeric(query.mol)
        cards: dict[tuple[int, str, str], dict[str, Any]] = {}
        for ref_idx in selected_reference_indices:
            reference = records[ref_idx]
            reference_smiles = canonical_isomeric(reference.mol)
            comparisons = (
                ("query", query.mol, reference_smiles),
                ("reference", reference.mol, query_smiles),
            )
            for changed_side, changed_mol, target_smiles in comparisons:
                for element, reduced_smiles in remove_terminal_halogen(changed_mol):
                    if reduced_smiles != target_smiles:
                        continue
                    direction = (
                        "query_has_extra"
                        if changed_side == "query"
                        else "reference_has_extra"
                    )
                    key = (ref_idx, element, direction)
                    cards[key] = {
                        "reference_index": ref_idx,
                        "measured_reference_label": reference.label,
                        "halogen": element,
                        "direction": direction,
                        "query_halogen_count": PairwiseReferenceJudge._halogen_count(
                            query
                        ),
                        "reference_halogen_count": PairwiseReferenceJudge._halogen_count(
                            reference
                        ),
                        "common_isomeric_structure": reduced_smiles,
                    }
        return [cards[key] for key in sorted(cards)]

    @staticmethod
    def _functional_group_counts(ref: MoleculeRecord) -> dict[str, int]:
        counts = {}
        for name, smarts in FUNCTIONAL_PATTERNS.items():
            query = Chem.MolFromSmarts(smarts)
            count = len(ref.mol.GetSubstructMatches(query)) if query else 0
            if count:
                counts[name] = count
        return counts

    @staticmethod
    def _pharmacophore_signature(mol: Chem.Mol, seed: int = 1136170) -> set[tuple[str, str, float]]:
        """Build a deterministic 3D labeled atom-pair distance fingerprint."""
        working = Chem.Mol(mol)
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = seed
        parameters.useRandomCoords = False
        if AllChem.EmbedMolecule(working, parameters) != 0:
            raise ValueError("Could not generate an ETKDG conformer")
        AllChem.MMFFOptimizeMolecule(working)
        classes = {
            "A": set(),
            "D": set(),
            "H": set(),
            "N": set(),
            "R": set(),
        }
        for atom in working.GetAtoms():
            symbol = atom.GetSymbol()
            index = atom.GetIdx()
            if symbol in {"N", "O"}:
                classes["A"].add(index)
            if symbol in {"N", "O"} and any(
                neighbor.GetSymbol() == "H" for neighbor in atom.GetNeighbors()
            ):
                classes["D"].add(index)
            if symbol in {"C", "F", "Cl", "Br", "I"}:
                classes["H"].add(index)
            if atom.GetFormalCharge() < 0:
                classes["N"].add(index)
            if atom.GetIsAromatic():
                classes["R"].add(index)

        signatures = set()
        conformer = working.GetConformer()
        atoms = sorted(set().union(*classes.values()))
        for first, second in __import__("itertools").combinations(atoms, 2):
            distance = conformer.GetAtomPosition(first).Distance(
                conformer.GetAtomPosition(second)
            )
            bucketed = round(float(distance), 1)
            for class_name, members in classes.items():
                if first not in members and second not in members:
                    continue
                for other_name in ("A", "D", "H", "N", "R"):
                    if class_name >= other_name:
                        continue
                    if (first in members and second in classes[other_name]) or (
                        second in members and first in classes[other_name]
                    ):
                        signatures.add((class_name, other_name, bucketed))
        return signatures

    @staticmethod
    def _pharmacophore_neighbor_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 5,
    ) -> str:
        """Show nearest training references in deterministic 3D pharmacophore space."""
        query_signature = PairwiseReferenceJudge._pharmacophore_signature(query.mol)
        candidates = []
        for idx in train_idx:
            signature = PairwiseReferenceJudge._pharmacophore_signature(
                records[idx].mol
            )
            similarity = len(query_signature & signature) / len(
                query_signature | signature
            )
            candidates.append((similarity, idx))
        candidates.sort(reverse=True)
        lines = []
        for similarity, idx in candidates[:limit]:
            reference = records[idx]
            lines.append(
                f"  ref={idx}; label={reference.label}; "
                f"pChEMBL={_fmt(reference.pchembl)}; "
                f"pharmacophore_similarity={_fmt(similarity)}; "
                f"SMILES={Chem.MolToSmiles(reference.mol, isomericSmiles=True)}"
            )
        return "\n".join(lines) if lines else "  no pharmacophore reference"

    @staticmethod
    def _functional_signature(ref: MoleculeRecord) -> str:
        parts = [
            f"{name}={count}"
            for name, count in PairwiseReferenceJudge._functional_group_counts(
                ref
            ).items()
        ]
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

    @staticmethod
    def _linker_type(ref: MoleculeRecord) -> str:
        """Classify the terminal substituent's attachment/linker chemistry."""
        fragments = PairwiseReferenceJudge._sidechain_signature(ref).split(
            " | "
        )
        best_text = ""
        best_score = -1
        for text in fragments:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                continue
            ring_atoms = sum(atom.IsInRing() for atom in mol.GetAtoms())
            heavy = sum(atom.GetSymbol() != "*" for atom in mol.GetAtoms())
            score = 100 * ring_atoms + heavy
            if score > best_score:
                best_score = score
                best_text = text
        if not best_text:
            return "none"
        if best_text.startswith("*O"):
            return "O-linker"
        if best_text.startswith("*C(=O)"):
            return "carbonyl"
        if best_text.startswith("*C=C") or best_text.startswith("*C#"):
            return "unsaturated-direct"
        if best_text.startswith("*CC") or best_text.startswith("*CCC"):
            return "alkyl-linker"
        if best_text.startswith("*C"):
            return "direct-carbon"
        if best_text.startswith("*N"):
            return "N-linker"
        if best_text.startswith("*S"):
            return "S-linker"
        return "other"

    @classmethod
    def _terminal_similarity(
        cls,
        query: MoleculeRecord,
        ref: MoleculeRecord,
    ) -> float:
        """Compare the full Murcko sidechain-fragment sets one-to-one.

        A maximum over every cross-pair lets one ubiquitous fragment (for
        example, a shared hydroxyl) produce a false perfect terminal match
        while ignoring all other substituent differences.  Match fragments
        without reuse and penalize unmatched fragments so the score reflects
        the whole set.
        """
        query_fragments = cls._sidechain_signature(query).split(" | ")
        ref_fragments = cls._sidechain_signature(ref).split(" | ")
        query_fps = []
        ref_fps = []
        for query_text in query_fragments:
            query_mol = Chem.MolFromSmiles(query_text)
            if query_mol is None:
                continue
            query_fps.append(
                AllChem.GetMorganFingerprintAsBitVect(
                    query_mol, 2, nBits=1024
                )
            )
        for ref_text in ref_fragments:
            ref_mol = Chem.MolFromSmiles(ref_text)
            if ref_mol is None:
                continue
            ref_fps.append(
                AllChem.GetMorganFingerprintAsBitVect(
                    ref_mol, 2, nBits=1024
                )
            )
        if not query_fps or not ref_fps:
            return SequenceMatcher(
                None,
                cls._sidechain_signature(query),
                cls._sidechain_signature(ref),
            ).ratio()

        similarities = [
            [tanimoto(q_fp, r_fp) for r_fp in ref_fps]
            for q_fp in query_fps
        ]
        # Put the smaller side on rows to keep the exact assignment state
        # space small for the few sidechain fragments typical of a molecule.
        if len(query_fps) <= len(ref_fps):
            weights = similarities
        else:
            weights = [
                [similarities[row][column] for row in range(len(query_fps))]
                for column in range(len(ref_fps))
            ]
        n_rows = len(weights)
        n_columns = len(weights[0])

        if n_columns <= 16:
            @lru_cache(maxsize=None)
            def best_assignment(row: int, used: int) -> float:
                if row == n_rows:
                    return 0.0
                best = best_assignment(row + 1, used)
                for column, similarity in enumerate(weights[row]):
                    bit = 1 << column
                    if not used & bit:
                        best = max(
                            best,
                            similarity
                            + best_assignment(row + 1, used | bit),
                        )
                return best

            matched_sum = best_assignment(0, 0)
        else:
            # Avoid exponential work on unusually fragmented molecules.  The
            # deterministic greedy matching still prevents fragment reuse.
            edges = sorted(
                (
                    (similarity, row, column)
                    for row, values in enumerate(weights)
                    for column, similarity in enumerate(values)
                ),
                reverse=True,
            )
            used_rows: set[int] = set()
            used_columns: set[int] = set()
            matched_sum = 0.0
            for similarity, row, column in edges:
                if row in used_rows or column in used_columns:
                    continue
                used_rows.add(row)
                used_columns.add(column)
                matched_sum += similarity
        return matched_sum / max(len(query_fps), len(ref_fps))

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
                f"linker[{PairwiseReferenceJudge._linker_type(ref)}]; "
                f"sidechains[{PairwiseReferenceJudge._sidechain_signature(ref)}]"
            )
        return "\n".join(lines) if lines else "  no exact-scaffold reference"

    @staticmethod
    def _constitutional_isomer_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 10,
    ) -> str:
        """Show measured same-formula isomers with different connectivity.

        These references isolate regioisomerism and scaffold placement while
        holding atom composition fixed.  The table is descriptive evidence for
        the LLM, not a label rule.
        """
        formula = rdMolDescriptors.CalcMolFormula(query.mol)
        candidates = [
            idx
            for idx in train_idx
            if rdMolDescriptors.CalcMolFormula(records[idx].mol) == formula
            and Chem.MolToSmiles(
                records[idx].mol, isomericSmiles=True
            ) != Chem.MolToSmiles(query.mol, isomericSmiles=True)
        ]
        candidates.sort(
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            )
        )
        lines = []
        for idx in candidates[:limit]:
            ref = records[idx]
            lines.append(
                f"  ref={idx}; label={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; "
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"same_murcko_scaffold="
                f"{bool(query.scaffold) and ref.scaffold == query.scaffold}; "
                f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}; "
                f"scaffold={ref.scaffold or '(acyclic)'}; "
                f"topology[{PairwiseReferenceJudge._topology_signature(ref)}]; "
                f"linker[{PairwiseReferenceJudge._linker_type(ref)}]; "
                f"functional_groups["
                f"{PairwiseReferenceJudge._functional_signature(ref)}]"
            )
        if not lines:
            return "  no same-formula constitutional isomer"
        return f"  query_formula={formula}\n" + "\n".join(lines)

    @staticmethod
    def _functional_group_neighbor_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit_per_group: int = 4,
        max_groups: int = 4,
    ) -> str:
        """Show nearest measured references sharing each query functional group."""
        query_groups = PairwiseReferenceJudge._functional_group_counts(query)
        priority = (
            "hydroxyl",
            "methoxy",
            "carboxyl",
            "ester",
            "urea",
            "nitrile",
            "azide",
            "halogen",
        )
        names = [name for name in priority if name in query_groups]
        names.extend(
            name
            for name in query_groups
            if name not in names and name not in {"ether", "amide", "thioether"}
        )
        blocks = []
        for name in names[:max_groups]:
            candidates = [
                idx
                for idx in train_idx
                if name
                in PairwiseReferenceJudge._functional_group_counts(
                    records[idx]
                )
            ]
            candidates.sort(
                key=lambda idx: (
                    -tanimoto(query.morgan, records[idx].morgan),
                    idx,
                )
            )
            lines = []
            for idx in candidates[:limit_per_group]:
                ref = records[idx]
                lines.append(
                    f"  ref={idx}; label={ref.label}; "
                    f"pChEMBL={_fmt(ref.pchembl)}; "
                    f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                    f"same_murcko_scaffold="
                    f"{bool(query.scaffold) and ref.scaffold == query.scaffold}; "
                    f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}"
                )
            if lines:
                blocks.append(
                    f"  query_group={name}; matches={len(candidates)}\n"
                    + "\n".join(lines)
                )
        return "\n".join(blocks) if blocks else "  no query-specific group"

    @staticmethod
    def _halogen_pattern_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 4,
    ) -> str:
        """Show exact-count halogen analogs plus the closest one-halogen neighbor."""
        query_halogens = PairwiseReferenceJudge._halogen_count(query)
        if not query_halogens:
            return "  no query halogens"
        lines = []
        for label in CLASSES:
            candidates = [
                idx
                for idx in train_idx
                if records[idx].label == label
                and PairwiseReferenceJudge._halogen_count(records[idx])
                == query_halogens
            ]
            candidates.sort(
                key=lambda idx: (
                    -tanimoto(query.morgan, records[idx].morgan),
                    idx,
                )
            )
            for idx in candidates[:limit]:
                ref = records[idx]
                lines.append(
                    f"  same_count_{label}; ref={idx}; "
                    f"pChEMBL={_fmt(ref.pchembl)}; "
                    f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                    f"same_murcko_scaffold="
                    f"{bool(query.scaffold) and ref.scaffold == query.scaffold}; "
                    f"linker[{PairwiseReferenceJudge._linker_type(ref)}]; "
                    f"sidechains[{PairwiseReferenceJudge._sidechain_signature(ref)}]; "
                    f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}"
                )
        nearest = sorted(
            train_idx,
            key=lambda idx: (-tanimoto(query.morgan, records[idx].morgan), idx),
        )
        for idx in nearest:
            ref = records[idx]
            ref_halogens = PairwiseReferenceJudge._halogen_count(ref)
            if (
                abs(ref_halogens - query_halogens) == 1
                and bool(query.scaffold)
                and ref.scaffold == query.scaffold
            ):
                lines.append(
                    f"  closest_same_scaffold_one_halogen_delta; ref={idx}; "
                    f"label={ref.label}; halogens={ref_halogens}; "
                    f"pChEMBL={_fmt(ref.pchembl)}; "
                    f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                    f"sidechains[{PairwiseReferenceJudge._sidechain_signature(ref)}]; "
                    f"SMILES={Chem.MolToSmiles(ref.mol, isomericSmiles=True)}"
                )
                break
        return "\n".join(lines) if lines else "  no exact-count halogen analog"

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
        pair_similarity_floor: float = 0.0,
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
                if pair_similarity_floor and pair_similarity < pair_similarity_floor:
                    continue
                score = (
                    0.40 * pair_similarity
                    + 0.35 * (0.5 * (test_a + test_i))
                    + 0.25 * float(scaffold_match)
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
            if result.canceled:
                logging.getLogger(__name__).warning(
                    "Local MCS calculation timed out for query row %s and reference row %s; comparison excluded.",
                    query.row, ref.row,
                )
                return None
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

    def build_pointwise_structure_prompt(
        self,
        records: list[MoleculeRecord],
        query_idx: int,
        reference_idx: int,
    ) -> list[dict]:
        """Build an activity-label-blind, single-reference structure analysis."""
        query = records[query_idx]
        reference = records[reference_idx]
        mcs = self._mcs_difference(query, reference)
        if mcs is None:
            mcs_text = "No reliable maximum-common-substructure comparison was available."
        else:
            fraction, atoms, query_fragments, reference_fragments = mcs
            mcs_text = (
                f"MCS atoms={atoms}; MCS fraction={_fmt(fraction)}; "
                f"query-only fragments={query_fragments or ['none']}; "
                f"reference-only fragments={reference_fragments or ['none']}"
            )
        descriptor_deltas = "\n".join(
            f"  {name}: query={_fmt(query.descriptors[name])}; "
            f"reference={_fmt(reference.descriptors[name])}; "
            f"reference_minus_query="
            f"{_fmt(reference.descriptors[name] - query.descriptors[name])}"
            for name in query.descriptors
            if name in reference.descriptors
        )
        query_smiles = Chem.MolToSmiles(query.mol, isomericSmiles=True)
        reference_smiles = Chem.MolToSmiles(reference.mol, isomericSmiles=True)
        same_scaffold = bool(query.scaffold) and query.scaffold == reference.scaffold
        same_constitution = Chem.MolToSmiles(
            query.mol, isomericSmiles=False
        ) == Chem.MolToSmiles(reference.mol, isomericSmiles=False)
        same_isomer = query_smiles == reference_smiles
        system = (
            "You are preparing one structure-only comparison card for a later "
            "molecular activity judgment. Analyze the query and this one "
            "reference independently. No assay outcomes or activity labels are "
            "provided. Do not predict bioactivity, potency, or an active/inactive "
            "class. Describe only what the molecular structures and listed "
            "computed comparisons support. Return only the requested JSON."
        )
        user = f"""SINGLE-REFERENCE STRUCTURE ANALYSIS

Query molecule (internal row {query_idx})
SMILES: {query_smiles}
Murcko scaffold: {query.scaffold or '(acyclic)'}
Functional groups: {self._functional_signature(query)}
Stereochemistry: {self._stereo_signature(query)}

One same-task reference molecule (internal row {reference_idx})
SMILES: {reference_smiles}
Murcko scaffold: {reference.scaffold or '(acyclic)'}
Functional groups: {self._functional_signature(reference)}
Stereochemistry: {self._stereo_signature(reference)}

Computed structural comparison
Morgan ECFP4 Tanimoto: {_fmt(tanimoto(query.morgan, reference.morgan))}
Same Murcko scaffold: {same_scaffold}
Same constitution ignoring stereochemistry: {same_constitution}
Same isomeric structure: {same_isomer}
{mcs_text}
Descriptor comparison (descriptive only):
{descriptor_deltas or '  no shared descriptors'}

Describe whether the reference is a useful structural analogue for comparing
with the query. Separate the shared scaffold from the changed regions. If the
MCS or substituent mapping is ambiguous, say so. Do not invent a biological
effect for any structural change. Keep each text field under 160 characters.

Return JSON with this schema (the analogy_level must be one of the four
listed values):
{{
  "analogy_level": "close",
  "shared_structural_features": "brief structure-grounded description",
  "query_specific_changes": "brief description or none",
  "reference_specific_changes": "brief description or none",
  "comparison_limit": "strongest structural ambiguity or limitation",
  "confidence": 0.0
}}"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def analyze_structure_pointwise(
        self,
        messages: list[dict],
        *,
        reference_idx: int,
        tag: str,
    ) -> PointwiseStructureCard:
        """Generate and validate an independent, label-blind structure card."""
        raw = ""
        last_error = None
        current = messages
        attempts = []
        for attempt in range(2):
            call = {}
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_pointwise_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs) or ""
                call = dict(getattr(self.llm, "last_call", None) or {})
                if call.get("truncated") or call.get("finish_reason") == "length":
                    last_error = "pointwise structure card was truncated"
                else:
                    parsed = safe_parse_json(raw)
                    if parsed is None:
                        last_error = "pointwise structure response was not valid JSON"
                    elif parsed.get("analogy_level") not in {
                        "close", "partial", "distant", "uncertain"
                    }:
                        last_error = "invalid pointwise analogy_level"
                    else:
                        try:
                            confidence = float(parsed["confidence"])
                        except (KeyError, TypeError, ValueError, OverflowError):
                            confidence = float("nan")
                        if (
                            isinstance(parsed.get("confidence"), bool)
                            or not math.isfinite(confidence)
                            or not 0.0 <= confidence <= 1.0
                        ):
                            last_error = "pointwise confidence must be between 0 and 1"
                        elif any(
                            not isinstance(parsed.get(key), str)
                            or len(parsed[key]) > 500
                            for key in (
                                "shared_structural_features",
                                "query_specific_changes",
                                "reference_specific_changes",
                                "comparison_limit",
                            )
                        ):
                            last_error = "pointwise structure fields must be strings"
                        else:
                            parsed["confidence"] = confidence
                            return PointwiseStructureCard(
                                reference_idx=reference_idx,
                                analogy_level=str(parsed["analogy_level"]),
                                shared_structural_features=parsed[
                                    "shared_structural_features"
                                ],
                                query_specific_changes=parsed[
                                    "query_specific_changes"
                                ],
                                reference_specific_changes=parsed[
                                    "reference_specific_changes"
                                ],
                                comparison_limit=parsed["comparison_limit"],
                                confidence=confidence,
                                parsed=parsed,
                                raw_response=raw,
                                call=call,
                                parsed_ok=True,
                                attempts=attempts
                                + [
                                    {
                                        "call": call,
                                        "accepted": True,
                                        "error": None,
                                        "raw_response": raw,
                                    }
                                ],
                            )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                call = dict(getattr(self.llm, "last_call", None) or {})
            attempts.append(
                {
                    "call": call,
                    "accepted": False,
                    "error": last_error,
                    "raw_response": raw,
                }
            )
            if attempt == 0:
                current = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"The previous structure-only response was unusable: "
                            f"{last_error}. Return one complete JSON object with "
                            "all required string fields and no activity prediction."
                        ),
                    },
                ]
        return PointwiseStructureCard(
            reference_idx=reference_idx,
            analogy_level="uncertain",
            shared_structural_features="",
            query_specific_changes="",
            reference_specific_changes="",
            comparison_limit="Pointwise structure analysis was unavailable.",
            confidence=0.0,
            parsed={},
            raw_response=raw,
            call=dict(getattr(self.llm, "last_call", None) or {}),
            parsed_ok=False,
            error=last_error,
            attempts=attempts,
        )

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
class: deletion from an active flexible benzophenone tends toward inactive,
while deletion from an inactive flexible benzophenone tends toward active.
A same-halogen reference is useful counter-evidence, but its absence is not by
itself a reason to retain the halogenated reference class. In a flexible aryl
ketone series, use the unsubstituted-H analog as the direct product of the
deletion and override the flip only for a measured local-pocket or substitution
effect, not merely because no exact H analog was measured.
A rigid fused/spiro polycyclic scaffold is more likely to retain the closest
reference's class after one halogen deletion. Use the measured same-scaffold
analogs, local substitution pattern, and the shape descriptors; override this
prior only when the local pattern gives a clear reason. Return active,
inactive, or Uncertain.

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

    def build_view_adjudication_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        panel: FinalChoice,
        deletion: FinalChoice,
    ) -> list[dict]:
        """Resolve a panel/deletion disagreement without a fixed override."""
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset,
            {"endpoint": "Binary activity classification.", "series": ""},
        )
        same_scaffold = sorted(
            (
                idx
                for idx in train_idx
                if query.scaffold and records[idx].scaffold == query.scaffold
            ),
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            ),
        )[:8]
        reference_lines = [
            (
                f"- ref={idx}; label={records[idx].label}; "
                f"pChEMBL={_fmt(records[idx].pchembl)}; "
                f"halogens={self._halogen_count(records[idx])}; "
                f"similarity={_fmt(tanimoto(query.morgan, records[idx].morgan))}; "
                f"SMILES={Chem.MolToSmiles(records[idx].mol, isomericSmiles=True)}"
            )
            for idx in same_scaffold
        ]
        panel_parsed = panel.parsed if isinstance(panel.parsed, dict) else {}
        deletion_parsed = (
            deletion.parsed if isinstance(deletion.parsed, dict) else {}
        )
        panel_evidence = {
            "label": panel.label,
            "confidence": panel.confidence,
            "class_contrast": panel_parsed.get("class_contrast"),
            "test_position": panel_parsed.get("test_position"),
            "counter_evidence": panel_parsed.get("counter_evidence"),
            "rationale": panel_parsed.get("rationale"),
        }
        deletion_evidence = {
            "label": deletion.label,
            "confidence": deletion.confidence,
            "scaffold_type": deletion_parsed.get("scaffold_type"),
            "halogen_change_interpretation": deletion_parsed.get(
                "halogen_change_interpretation"
            ),
            "rationale": deletion_parsed.get("rationale"),
        }
        system = (
            "You are adjudicating two traceable judgments from the same "
            "measured reference set. Treat the panel judgment as the primary "
            "whole-panel comparison and the halogen-deletion view as an "
            "auxiliary local hypothesis. Do not decide from confidence alone. "
            "Override the panel only when the deletion judgment identifies "
            "specific applicable measured evidence, such as a close measured "
            "dehalogenation pair/direction or a measured reference close enough "
            "to an activity threshold that the stated deletion plausibly flips "
            "it. Without measured potency or a direct measured halogen-matched "
            "comparison, generic scaffold-rigidity or flexibility reasoning is "
            "insufficient to override the panel. Return only JSON."
        )
        user = f"""TASK
Dataset: {dataset}
Endpoint: {context['endpoint']}
Chemical series: {context['series']}

TEST COMPOUND
SMILES: {Chem.MolToSmiles(query.mol, isomericSmiles=True)}
Murcko scaffold: {query.scaffold or '(acyclic)'}
halogens: {self._halogen_count(query)}
functional_groups: {self._functional_signature(query)}

NEAREST SAME-SCAFFOLD MEASURED REFERENCES
{chr(10).join(reference_lines) if reference_lines else '- none'}

PANEL JUDGMENT (primary)
{json.dumps(panel_evidence, indent=2, ensure_ascii=False)}

DELETION JUDGMENT (auxiliary)
{json.dumps(deletion_evidence, indent=2, ensure_ascii=False)}

QUESTION
The two judgments disagree. Decide which conclusion is better supported by
the measured references. A deletion argument that merely assumes a flexible
scaffold should flip activity, without a measured local pair or threshold-
relevant measurement, should not override the whole-panel judgment. Conversely,
retain the deletion conclusion when it identifies an applicable measured local
comparison that the panel omitted or underweighted.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive" or "Uncertain",
  "confidence": 0.0 to 1.0,
  "decision": "panel" or "deletion" or "uncertain",
  "decisive_evidence": "one sentence naming the evidence that decides it",
  "rationale": "2-3 concise sentences"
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
        invariant: bool = False,
    ) -> str:
        """Rank training analogs by Murcko sidechain string similarity."""
        query_sidechains = PairwiseReferenceJudge._sidechain_signature(query)
        def fragments(signature: str) -> Counter:
            if signature in {"none", "unavailable"}:
                return Counter()
            return Counter(re.sub(r"\[\d+\*\]", "*", item) for item in signature.split(" | "))

        query_fragments = fragments(query_sidechains) if invariant else None
        candidates = []
        for idx in train_idx:
            ref = records[idx]
            sidechains = PairwiseReferenceJudge._sidechain_signature(ref)
            if invariant:
                reference_fragments = fragments(sidechains)
                intersection = sum((query_fragments & reference_fragments).values())
                union = sum((query_fragments | reference_fragments).values())
                ratio = intersection / union if union else 0.0
                sidechains = " | ".join(sorted(reference_fragments.elements())) or "none"
            else:
                ratio = SequenceMatcher(None, query_sidechains, sidechains).ratio()
            candidates.append(
                (
                    ratio,
                    tanimoto(query.morgan, ref.morgan),
                    idx,
                    sidechains,
                )
            )
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        if invariant:
            query_sidechains = " | ".join(sorted(query_fragments.elements())) or "none"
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

    @staticmethod
    def _assay_cliff_context(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        excluded_reference_indices: set[int],
        limit: int = 2,
    ) -> str:
        """Find close cross-class examples from the outer training fold only."""
        candidates = []
        for active_ref in train_idx:
            active = records[active_ref]
            if active.label != "active" or active.pchembl is None:
                continue
            active_similarity = tanimoto(
                records[query_idx].morgan, active.morgan
            )
            for inactive_ref in train_idx:
                inactive = records[inactive_ref]
                if (
                    inactive.label != "inactive"
                    or inactive.pchembl is None
                    or active_ref in excluded_reference_indices
                    or inactive_ref in excluded_reference_indices
                ):
                    continue
                inactive_similarity = tanimoto(
                    records[query_idx].morgan, inactive.morgan
                )
                denominator = active_similarity + inactive_similarity
                relevance = (
                    2.0 * active_similarity * inactive_similarity / denominator
                    if denominator
                    else 0.0
                )
                pair_similarity = tanimoto(active.morgan, inactive.morgan)
                candidates.append(
                    (
                        relevance,
                        pair_similarity,
                        active_ref,
                        inactive_ref,
                        active_similarity,
                        inactive_similarity,
                    )
                )
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))

        selected = []
        used_active = set()
        used_inactive = set()
        for candidate in candidates:
            _, _, active_ref, inactive_ref, _, _ = candidate
            if active_ref in used_active or inactive_ref in used_inactive:
                continue
            selected.append(candidate)
            used_active.add(active_ref)
            used_inactive.add(inactive_ref)
            if len(selected) >= limit:
                break

        lines = []
        for pair_id, candidate in enumerate(selected, start=1):
            _, pair_similarity, active_ref, inactive_ref, sim_a, sim_i = candidate
            active = records[active_ref]
            inactive = records[inactive_ref]
            gap = abs(active.pchembl - inactive.pchembl)
            lines.append(
                f"  example {pair_id}: active ref=C{active_ref + 1:02d} "
                f"pChEMBL={_fmt(active.pchembl)} "
                f"query_similarity={_fmt(sim_a)} "
                f"sidechains[{PairwiseReferenceJudge._sidechain_signature(active)}] "
                f"| inactive ref=C{inactive_ref + 1:02d} "
                f"pChEMBL={_fmt(inactive.pchembl)} "
                f"query_similarity={_fmt(sim_i)} "
                f"sidechains[{PairwiseReferenceJudge._sidechain_signature(inactive)}] "
                f"| pair_similarity={_fmt(pair_similarity)} "
                f"| absolute_measured_pChEMBL_gap={_fmt(gap)}"
            )
        return "\n".join(lines)

    @staticmethod
    def _local_sar_landscape(
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        excluded_reference_indices: set[int],
        per_class: int = 3,
    ) -> str:
        """Describe a query-local graph of measured same-assay relationships.

        Only outer-training molecules are nodes. The query's label and potency
        are never read. The graph is evidence for the LLM to interpret, not a
        voting or classification rule.
        """
        query = records[query_idx]
        nodes = []
        for label in ("active", "inactive"):
            class_candidates = [
                idx
                for idx in train_idx
                if records[idx].label == label
                and records[idx].pchembl is not None
                and idx not in excluded_reference_indices
            ]
            class_candidates.sort(
                key=lambda idx: (
                    -tanimoto(query.morgan, records[idx].morgan),
                    idx,
                )
            )
            nodes.extend(class_candidates[:per_class])

        if not any(records[idx].label == "active" for idx in nodes) or not any(
            records[idx].label == "inactive" for idx in nodes
        ):
            return "Insufficient same-assay training references for a two-class local SAR map."

        node_lines = []
        for idx in nodes:
            record = records[idx]
            node_lines.append(
                f"  C{idx + 1:02d}: measured_class={record.label}; "
                f"pChEMBL={_fmt(record.pchembl)}; "
                f"query_Morgan_Tanimoto={_fmt(tanimoto(query.morgan, record.morgan))}; "
                f"sidechains={PairwiseReferenceJudge._sidechain_signature(record)}"
            )

        edge_lines = []
        for pos, left_idx in enumerate(nodes):
            left = records[left_idx]
            for right_idx in nodes[pos + 1:]:
                right = records[right_idx]
                relation = (
                    "same measured class"
                    if left.label == right.label
                    else "different measured classes"
                )
                gap = abs(float(left.pchembl) - float(right.pchembl))
                edge_lines.append(
                    (
                        tanimoto(left.morgan, right.morgan),
                        min(
                            tanimoto(query.morgan, left.morgan),
                            tanimoto(query.morgan, right.morgan),
                        ),
                        f"  C{left_idx + 1:02d}—C{right_idx + 1:02d}: {relation}; "
                        f"reference_Morgan_Tanimoto={_fmt(tanimoto(left.morgan, right.morgan))}; "
                        f"absolute_pChEMBL_gap={_fmt(gap)}",
                    )
                )
        edge_lines.sort(key=lambda item: (-item[0], -item[1]))

        return "\n".join(
            (
                "SAME-ASSAY LOCAL SAR MAP (outer-training molecules only)",
                "Nodes are the closest available measured references in each "
                "class, excluding the references in this judgment pair. "
                "Edges report observed structure and potency relationships; "
                "they are not class votes or an answer rule.",
                "NODES:",
                *node_lines,
                "LOCAL EDGES:",
                *(item[2] for item in edge_lines),
                "Use close same-class and cross-class relationships to assess "
                "whether a local structure–activity trend transfers to the "
                "test. Inspect the test's specific structural changes; do not "
                "copy the nearest node or decide by class counts.",
            )
        )

    @staticmethod
    def _matched_molecular_series_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 12,
    ) -> str:
        """Align same-scaffold, same-task training analogs by R-group site.

        The query structure defines the Murcko core and R-group labels. Only
        outer-training references with that exact core are included; the query
        label is never read or serialized. This is structured assay evidence,
        not a classifier or a class-vote rule.
        """
        core = MurckoScaffold.GetScaffoldForMol(query.mol)
        if core.GetNumAtoms() == 0:
            return "No cyclic Murcko core is available for an aligned series."
        query_scaffold = Chem.MolToSmiles(core, isomericSmiles=True)
        reference_indices = [
            idx
            for idx in train_idx
            if records[idx].scaffold == query_scaffold
        ]
        if not reference_indices:
            return (
                "No outer-training molecule from this task shares the exact "
                "Murcko core; there is no matched molecular series evidence."
            )

        params = rdRGroupDecomposition.RGroupDecompositionParameters()
        params.onlyMatchAtRGroups = False
        params.allowNonTerminalRGroups = True
        decomposition = rdRGroupDecomposition.RGroupDecomposition([core], params)
        ordered_indices = sorted(
            reference_indices,
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            ),
        )[:limit]
        decomposition.Add(query.mol)
        for idx in ordered_indices:
            decomposition.Add(records[idx].mol)
        if not decomposition.Process():
            return "R-group alignment failed for the same-scaffold training analogs."

        decomposed = decomposition.GetRGroupsAsRows(asSmiles=True)
        if len(decomposed) != len(ordered_indices) + 1:
            return "R-group alignment returned incomplete same-scaffold evidence."
        query_row = dict(decomposed[0])
        reference_rows = [dict(row) for row in decomposed[1:]]
        positions = sorted(
            {
                key
                for row in decomposed
                for key in row
                if key.startswith("R") and key[1:].isdigit()
            },
            key=lambda key: int(key[1:]),
        )
        if not positions:
            return "The same-scaffold analogs have no variable R-group sites."

        def site_text(row: dict[str, str]) -> str:
            return "; ".join(
                f"{site}={row.get(site, '∅') or '∅'}" for site in positions
            )

        lines = [
            "SAME-ASSAY MATCHED MOLECULAR SERIES (outer-training references only)",
            "The query and references share the exact Murcko core shown above. "
            "R1, R2, ... align variable sites across this one series; labels "
            "are observed assay outcomes, not rules to copy.",
            f"QUERY variable sites (label withheld): {site_text(query_row)}",
        ]
        for idx, row in zip(ordered_indices, reference_rows):
            ref = records[idx]
            lines.append(
                f"  C{idx + 1:02d}: measured_class={ref.label}; "
                f"pChEMBL={_fmt(ref.pchembl)}; {site_text(row)}"
            )
        lines.append(
            "Compare the smallest R-group changes and any conflicting "
            "same-assay outcomes. Do not classify by majority or by one "
            "substituent in isolation."
        )
        return "\n".join(lines)

    @staticmethod
    def _local_site_support_evidence(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
        limit: int = 8,
    ) -> str:
        """Report exact-core R-group support without assigning a class.

        The query's label and measured potency are never read. The table only
        separates direct same-core measurements from core edits and different
        R-group values, which are analogical extrapolations.
        """
        core_refs = [
            idx
            for idx in train_idx
            if query.scaffold and records[idx].scaffold == query.scaffold
        ]
        if not core_refs:
            def nearest(label: str) -> tuple[int, float] | None:
                candidates = [
                    idx for idx in train_idx if records[idx].label == label
                ]
                if not candidates:
                    return None
                best = max(
                    candidates,
                    key=lambda idx: (
                        tanimoto(query.morgan, records[idx].morgan),
                        -idx,
                    ),
                )
                return best, tanimoto(query.morgan, records[best].morgan)

            active_nn = nearest("active")
            inactive_nn = nearest("inactive")
            lines = [
                "LOCAL-SITE SUPPORT (outer-training references only; descriptive)",
                "No exact-core measured reference is available for the test.",
                (
                    "Nearest active core edit: "
                    f"C{active_nn[0] + 1:02d} "
                    f"(pChEMBL={_fmt(records[active_nn[0]].pchembl)}, "
                    f"Morgan_Tanimoto={_fmt(active_nn[1])})."
                    if active_nn is not None
                    else "Nearest active core edit: none."
                ),
                (
                    "Nearest inactive core edit: "
                    f"C{inactive_nn[0] + 1:02d} "
                    f"(pChEMBL={_fmt(records[inactive_nn[0]].pchembl)}, "
                    f"Morgan_Tanimoto={_fmt(inactive_nn[1])})."
                    if inactive_nn is not None
                    else "Nearest inactive core edit: none."
                ),
                "A core edit is an analogical boundary, not a direct same-core "
                "measurement. Do not treat it as equivalent to the test's "
                "unmeasured local change.",
            ]
            return "\n".join(lines)

        core = MurckoScaffold.GetScaffoldForMol(query.mol)
        if core.GetNumAtoms() == 0:
            return "No cyclic Murcko core is available for exact R-group support."

        params = rdRGroupDecomposition.RGroupDecompositionParameters()
        params.onlyMatchAtRGroups = False
        params.allowNonTerminalRGroups = True
        decomposition = rdRGroupDecomposition.RGroupDecomposition([core], params)
        decomposition.Add(query.mol)
        ordered_refs = sorted(
            core_refs,
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            ),
        )
        for idx in ordered_refs:
            decomposition.Add(records[idx].mol)
        if not decomposition.Process():
            return (
                "Exact-core references exist, but R-group alignment failed; "
                "do not infer a direct local-site match from similarity alone."
            )

        rows = decomposition.GetRGroupsAsRows(asSmiles=True)
        if len(rows) != len(ordered_refs) + 1:
            return (
                "Exact-core references exist, but R-group alignment returned "
                "incomplete support evidence."
            )
        query_row = dict(rows[0])
        reference_rows = [dict(row) for row in rows[1:]]
        positions = sorted(
            {
                key
                for row in rows
                for key in row
                if key.startswith("R") and key[1:].isdigit()
            },
            key=lambda key: int(key[1:]),
        )
        if not positions:
            return "The exact-core references have no variable R-group sites."

        def display(value: str | None) -> str:
            if not value:
                return "none"
            return re.sub(r"\[\*:\d+\]", "", value) or "H"

        lines = [
            "LOCAL-SITE SUPPORT (outer-training references only; descriptive)",
            (
                f"Exact-core measured references: {len(ordered_refs)} "
                f"(active={sum(records[idx].label == 'active' for idx in ordered_refs)}, "
                f"inactive={sum(records[idx].label == 'inactive' for idx in ordered_refs)})."
            ),
            "Nearest exact-core rows:",
        ]
        for idx, row in list(zip(ordered_refs, reference_rows))[:limit]:
            values = "; ".join(
                f"{site}={display(row.get(site))}" for site in positions
            )
            lines.append(
                f"  C{idx + 1:02d}: label={records[idx].label}; "
                f"pChEMBL={_fmt(records[idx].pchembl)}; "
                f"similarity={_fmt(tanimoto(query.morgan, records[idx].morgan))}; "
                f"{values}"
            )

        lines.append("Exact R-group matches to the test:")
        for site in positions:
            query_value = query_row.get(site)
            active_values = sorted(
                {
                    display(row.get(site))
                    for idx, row in zip(ordered_refs, reference_rows)
                    if records[idx].label == "active"
                }
            )
            inactive_values = sorted(
                {
                    display(row.get(site))
                    for idx, row in zip(ordered_refs, reference_rows)
                    if records[idx].label == "inactive"
                }
            )
            active_exact = [
                f"C{idx + 1:02d}"
                for idx, row in zip(ordered_refs, reference_rows)
                if records[idx].label == "active"
                and row.get(site) == query_value
            ]
            inactive_exact = [
                f"C{idx + 1:02d}"
                for idx, row in zip(ordered_refs, reference_rows)
                if records[idx].label == "inactive"
                and row.get(site) == query_value
            ]
            lines.append(
                f"  {site}: query={display(query_value)}; "
                f"active_exact={','.join(active_exact) or 'none'}; "
                f"inactive_exact={','.join(inactive_exact) or 'none'}; "
                f"active_values={{{','.join(active_values) or 'none'}}}; "
                f"inactive_values={{{','.join(inactive_values) or 'none'}}}"
            )
        lines.append(
            "A matching R-group is direct local support for that class. A "
            "different R-group or a core edit is an analogical extrapolation, "
            "not an equivalent measurement; this table is not a vote."
        )
        return "\n".join(lines)

    @staticmethod
    def _local_site_support_status(
        query: MoleculeRecord,
        records: list[MoleculeRecord],
        train_idx: list[int],
    ) -> dict[str, Any]:
        """Return training-only exact-core support facts for a review gate."""
        core_refs = [
            idx
            for idx in train_idx
            if query.scaffold and records[idx].scaffold == query.scaffold
        ]
        status: dict[str, Any] = {
            "exact_core_reference_count": len(core_refs),
            "key_site": None,
            "query_key_value": None,
            "direct_active_match": False,
            "direct_inactive_match": False,
            "active_key_values": [],
            "inactive_key_values": [],
        }
        if not core_refs:
            return status
        core = MurckoScaffold.GetScaffoldForMol(query.mol)
        if core.GetNumAtoms() == 0:
            return status
        params = rdRGroupDecomposition.RGroupDecompositionParameters()
        params.onlyMatchAtRGroups = False
        params.allowNonTerminalRGroups = True
        decomposition = rdRGroupDecomposition.RGroupDecomposition([core], params)
        decomposition.Add(query.mol)
        ordered_refs = sorted(
            core_refs,
            key=lambda idx: (
                -tanimoto(query.morgan, records[idx].morgan),
                idx,
            ),
        )
        for idx in ordered_refs:
            decomposition.Add(records[idx].mol)
        if not decomposition.Process():
            return status
        rows = decomposition.GetRGroupsAsRows(asSmiles=True)
        if len(rows) != len(ordered_refs) + 1:
            return status
        query_row = dict(rows[0])
        reference_rows = [dict(row) for row in rows[1:]]
        positions = sorted(
            {
                key
                for row in rows
                for key in row
                if key.startswith("R") and key[1:].isdigit()
            },
            key=lambda key: int(key[1:]),
        )
        if not positions:
            return status

        def display(value: str | None) -> str:
            if not value:
                return "none"
            return re.sub(r"\[\*:\d+\]", "", value) or "H"

        best: tuple[int, str, set[str], set[str], str | None] | None = None
        for site in positions:
            active_values = {
                display(row.get(site))
                for idx, row in zip(ordered_refs, reference_rows)
                if records[idx].label == "active"
            }
            inactive_values = {
                display(row.get(site))
                for idx, row in zip(ordered_refs, reference_rows)
                if records[idx].label == "inactive"
            }
            query_value = display(query_row.get(site))
            score = len(active_values.symmetric_difference(inactive_values))
            if query_value not in active_values:
                score += 1
            if query_value not in inactive_values:
                score += 1
            candidate = (
                score,
                site,
                active_values,
                inactive_values,
                query_value,
            )
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            return status
        _, site, active_values, inactive_values, query_value = best
        status.update(
            {
                "key_site": site,
                "query_key_value": query_value,
                "direct_active_match": query_value in active_values,
                "direct_inactive_match": query_value in inactive_values,
                "active_key_values": sorted(active_values),
                "inactive_key_values": sorted(inactive_values),
            }
        )
        return status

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
        excluded_reference_indices: set[int] | None = None,
        pair_similarity_mode: str = "morgan",
        pointwise_structure_cards: dict[int, PointwiseStructureCard] | None = None,
    ) -> list[dict]:
        query = records[query_idx]
        a = records[active_ref]
        i = records[inactive_ref]
        if active_side == "A":
            side_a, side_b = a, i
            side_a_idx, side_b_idx = active_ref, inactive_ref
        else:
            side_a, side_b = i, a
            side_a_idx, side_b_idx = inactive_ref, active_ref
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        prompt_dataset = dataset
        series_line = f"Chemical series: {context['series']}"
        if self.blind_assay_identity:
            if dataset != "CHEMBL1136170":
                raise ValueError(
                    "Explicit assay-identity blinding is currently defined only "
                    "for CHEMBL1136170; add a task-specific, scientifically "
                    "verified anonymous endpoint before using it elsewhere."
                )
            cutoff = task_label_cutoff(dataset)
            context = {
                "endpoint": (
                    "Single-target in vitro binding affinity measured by IC50 "
                    "in nM in one assay. The supplied class definition is "
                    f"active when same-assay pChEMBL >= {cutoff:g} and inactive "
                    "below that cutoff."
                ),
                "series": "",
            }
            prompt_dataset = "assay-specific binding classification (identity withheld)"
            series_line = ""
        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )

        def ref_block(letter: str, ref: MoleculeRecord, ref_idx: int) -> str:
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
            similarity_text = (
                f"test_similarity={_fmt(tanimoto(query.morgan, ref.morgan))}\n"
                if pair_similarity_mode == "morgan"
                else (
                    f"test_similarity_morgan={_fmt(tanimoto(query.morgan, ref.morgan))}\n"
                    f"retrieval_similarity_{pair_similarity_mode.replace('-', '_')}="
                    f"{_fmt(_pair_retrieval_similarity(query, ref, pair_similarity_mode))}\n"
                )
            )
            pointwise_card = (
                pointwise_structure_cards.get(ref_idx)
                if pointwise_structure_cards
                else None
            )
            pointwise_text = ""
            if pointwise_card is not None:
                pointwise_text = (
                    "label_blind_pointwise_structure_card: "
                    + json.dumps(pointwise_card.parsed, ensure_ascii=False)
                    + "\n"
                )
            return (
                f"REFERENCE {letter}\n"
                f"supplied_label: {ref.label}\n"
                f"measured_pchembl: {_fmt(ref.pchembl)}\n"
                f"{auxiliary_line}"
                f"{_molecule_structure_line(ref.mol, self.molecule_structure_format)}\n"
                f"Murcko_scaffold: {ref.scaffold or '(acyclic)'}\n"
                f"{similarity_text}"
                f"test_relation: constitution_match={same_constitution}, "
                f"isomeric_match={same_isomer}\n"
                f"heavy_atom_delta={_fmt(heavy_atom_delta)}\n"
                f"element_counts: {self._element_signature(ref)}\n"
                f"ring_composition: {self._ring_signature(ref)}\n"
                f"functional_groups: {self._functional_signature(ref)}\n"
                f"sidechain_fragments: {self._sidechain_signature(ref)}\n"
                f"stereochemistry: {self._stereo_signature(ref)}\n"
                f"{pointwise_text}"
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

        assay_cliff_block = ""
        if self.include_assay_cliff_context and train_idx:
            cliff_examples = self._assay_cliff_context(
                records,
                query_idx,
                train_idx,
                excluded_reference_indices or {active_ref, inactive_ref},
            )
            if cliff_examples:
                assay_cliff_block = f"""
SAME-ASSAY TRAINING ANALOG CONTRASTS (context only)
These measured active/inactive pairs come from the outer training fold and do
not reuse references in the selected judgment pairs. They illustrate how
local structural changes have aligned with measured potency differences in
this assay. Use them as calibration examples, not votes or direct test
predictions. A similar pair or measured potency gap does not decide the test
class; assess the test structure independently.
{cliff_examples}
"""

        local_sar_landscape_block = ""
        if self.include_local_sar_landscape and train_idx:
            landscape = self._local_sar_landscape(
                records,
                query_idx,
                train_idx,
                excluded_reference_indices or {active_ref, inactive_ref},
            )
            local_sar_landscape_block = f"\n{landscape}\n"

        mms_series_block = ""
        if self.include_mms_series_evidence and train_idx:
            series_evidence = self._matched_molecular_series_evidence(
                query,
                records,
                train_idx,
            )
            mms_series_block = f"\n{series_evidence}\n"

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
        if self.molecule_structure_format == "graph-json":
            system += (
                " Molecular structures are encoded as graph JSON: each atom "
                "has a local id, element, aromaticity, formal charge, and "
                "attached hydrogen count; each bond names its two atom ids, "
                "bond order, and aromaticity. Aromatic bond order is 1.5. "
                "Tetrahedral and double-bond stereochemistry is included when "
                "specified. Atom ids are arbitrary local references, not "
                "chemical labels."
            )
        if assay_cliff_block:
            system += (
                " You may also see separate same-assay training analog pairs; "
                "use them only to calibrate how observed local changes behaved "
                "in this assay, never as a direct label transfer."
            )
        if local_sar_landscape_block:
            system += (
                " A query-local map of same-assay measured molecules and their "
                "pairwise structural/potency relationships may also be shown. "
                "Use it to judge whether nearby SAR is consistent or conflicting; "
                "it is evidence for your independent classification, not a vote "
                "or formula."
            )
        if mms_series_block:
            system += (
                " When same-core analogs are available, compare their aligned "
                "substituent sites and assay outcomes; do not use a class-count "
                "or single-fragment rule."
            )
        user = f"""TASK
Dataset: {prompt_dataset}
Endpoint: {context['endpoint']}
{series_line}
{prior_block}

TEST COMPOUND
{_molecule_structure_line(query.mol, self.molecule_structure_format)}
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
{ref_block('A', side_a, side_a_idx)}

{ref_block('B', side_b, side_b_idx)}
{structural_block}
{assay_cliff_block}
{local_sar_landscape_block}
{mms_series_block}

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
        if self.neutral_label_codes:
            code_map = (
                {"active": "Class X", "inactive": "Class Y"}
                if query_idx % 2 == 0
                else {"active": "Class Y", "inactive": "Class X"}
            )

            def replace_class_words(text: str) -> str:
                encoded = re.sub(
                    r"\b(active|inactive)\b",
                    lambda match: code_map[match.group(1).lower()],
                    text,
                    flags=re.IGNORECASE,
                )
                if re.search(r"\b(?:active|inactive)\b", encoded, re.IGNORECASE):
                    raise ValueError("Neutral class-code prompt retained label words.")
                return encoded

            system = replace_class_words(system)
            user = replace_class_words(user)
        if self.blind_assay_identity:
            prompt_text = f"{system}\n{user}".casefold()
            explicit_identity_markers = (
                "chembl1136170",
                "chembl759452",
                "ppar",
                "thiazolidine",
            )
            leaked_markers = [
                marker
                for marker in explicit_identity_markers
                if marker in prompt_text
            ]
            if leaked_markers:
                raise ValueError(
                    "Assay-identity blinding failed; explicit identity markers "
                    f"remain in the prompt: {leaked_markers}"
                )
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
        retrieval_aware: bool = False,
        crossfit_cases: list[dict] | None = None,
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
        retrieval_votes = Counter()
        for pair_id, ((active_ref, inactive_ref, score), choice) in enumerate(
            zip(pairs, choices)
        ):
            active = records[active_ref]
            inactive = records[inactive_ref]
            parsed = choice.parsed or {}
            estimate = parsed.get("pchembl_estimate")
            estimate_text = (
                "unavailable"
                if estimate is None
                else _fmt(float(estimate))
            )
            retrieval_line = ""
            if retrieval_aware:
                active_similarity = _pair_retrieval_similarity(
                    query, active, self.pair_similarity_mode
                )
                inactive_similarity = _pair_retrieval_similarity(
                    query, inactive, self.pair_similarity_mode
                )
                if active_similarity > inactive_similarity:
                    closer_reference = "active"
                elif inactive_similarity > active_similarity:
                    closer_reference = "inactive"
                else:
                    closer_reference = "tie"
                retrieval_votes[closer_reference] += 1
                retrieval_line = (
                    f"same-fold {self.pair_similarity_mode} similarity-only view: "
                    f"test-to-active={_fmt(active_similarity)}, "
                    f"test-to-inactive={_fmt(inactive_similarity)}, "
                    f"closer reference={closer_reference}"
                )
            pair_lines.append(
                "\n".join(
                    (
                        f"PAIR {pair_id} (selection score {_fmt(score)})",
                        f"A active: {Chem.MolToSmiles(active.mol, isomericSmiles=True)}",
                        f"  pChEMBL={_fmt(active.pchembl)}",
                        f"B inactive: {Chem.MolToSmiles(inactive.mol, isomericSmiles=True)}",
                        f"  pChEMBL={_fmt(inactive.pchembl)}",
                        *([retrieval_line] if retrieval_line else []),
                        f"pair judgment={choice.choice} "
                        f"(confidence {_fmt(choice.confidence)})",
                        f"LLM potency estimate (hypothesis, not measurement)={estimate_text}",
                        f"pair rationale={parsed.get('rationale', '')}",
                        f"counter_evidence={parsed.get('counter_evidence', '')}",
                    )
                )
            )
        retrieval_summary = ""
        if retrieval_aware:
            retrieval_label = (
                max(
                    ("active", "inactive"),
                    key=lambda label: retrieval_votes[label],
                )
                if retrieval_votes["active"] != retrieval_votes["inactive"]
                else "tie"
            )
            retrieval_summary = f"""
SAME-FOLD STRUCTURE-RETRIEVAL VIEW
The pair references above were selected from this assay's outer training fold.
The listed {self.pair_similarity_mode} similarities compare the test structure
with each measured reference; the closer-reference tally is a structural-only
control, not an activity measurement or a fixed classification rule. It may
be informative when local analogs are relevant, but a genuine activity cliff
can reverse a nearest-structure trend. Retrieval tally: active closer in
{retrieval_votes['active']} pair(s), inactive closer in
{retrieval_votes['inactive']} pair(s), ties in {retrieval_votes['tie']};
majority view={retrieval_label}. If your final label differs from this view,
identify the assay-matched structural or potency evidence that outweighs it.
"""
        usable_crossfit_cases = [
            case
            for case in (crossfit_cases or [])
            if case.get("eligible_for_prompt")
        ]
        crossfit_block = ""
        if usable_crossfit_cases:
            case_lines = []
            for case in usable_crossfit_cases:
                measured = case.get("measured_pchembl")
                measured_text = (
                    "unavailable" if measured is None else _fmt(float(measured))
                )
                case_lines.append(
                    "\n".join(
                        (
                            f"{case['sample_id']}:",
                            f"  SMILES: {case['smiles']}",
                            f"  inner-fold MolActAgent prediction: "
                            f"{case['inner_prediction']}",
                            f"  measured same-assay class: "
                            f"{case['observed_label']}",
                            f"  measured same-assay pChEMBL: {measured_text}",
                            f"  structural similarity to test: "
                            f"{_fmt(float(case['similarity_to_outer_test']))}",
                        )
                    )
                )
            crossfit_block = (
                "\n\nCROSS-FITTED SAME-ASSAY EXAMPLES\n"
                "Each molecule below was first classified by the same "
                "pairwise LLM procedure using an inner training fold that "
                "excluded that molecule and its label. The reported class and "
                "pChEMBL are its measured outcomes from this assay. Some "
                "first-pass predictions may be wrong. These examples are "
                "feedback, not votes or rules: compare their structures and "
                "measured outcomes with the test, and do not apply a blanket "
                "correction to either class.\n"
                + "\n".join(case_lines)
                + "\n"
            )
        system = (
            "You are the final adjudicator for a molecular activity "
            "classification. You receive several active/inactive reference "
            "comparisons that were already judged independently. Decide the "
            "test compound's class from the measured analog evidence. Do not "
            "default to active, and do not use a single structural feature as "
            "a hard rule. Pairwise potency estimates are uncalibrated LLM "
            "hypotheses, not measurements or votes; do not average them or "
            "apply the assay cutoff mechanically. Use them only as uncertain "
            "supporting evidence alongside the measured reference labels, "
            "structures, and counter-evidence. Return only the requested JSON "
            "object."
        )
        if retrieval_aware:
            system += (
                " A same-fold similarity-only retrieval view is also supplied. "
                "Treat it as one structural evidence source, never as a "
                "precomputed answer; independently assess whether its closest "
                "reference is chemically and assay-relevant."
            )
        if crossfit_block:
            system += (
                " You also receive same-assay, cross-fitted examples pairing "
                "prior MolActAgent predictions with verified measurements. "
                "Use only examples whose chemistry is relevant; never infer a "
                "global prediction-flipping rule from their errors."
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
{retrieval_summary}
{crossfit_block}

QUESTION
Should the test compound be classified active or inactive? Resolve conflicts
by identifying which reference pair is most relevant to the test's actual
structural change, not by counting how often the word active appears. Examine
whether the estimated potency is meaningfully separated from the assay's
active/inactive boundary, but do not let a rounded estimate or the cutoff alone
determine the class. Give a decisive class; do not return Uncertain.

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

    def build_blind_conflict_review_prompt(
        self,
        dataset: str,
        records: list[MoleculeRecord],
        query_idx: int,
        train_idx: list[int],
        pairs: list[tuple[int, int, float]],
    ) -> list[dict]:
        """Build an independent review prompt without first-stage judgments."""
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
        key_descriptors = (
            "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
            "NumRotatableBonds", "RingCount", "NumAromaticRings",
            "NumAliphaticRings", "FractionCSP3", "HeavyAtomCount",
            "NumHeteroatoms", "qed",
        )

        def reference_line(ref_idx: int, label: str) -> str:
            ref = records[ref_idx]
            properties = ", ".join(
                f"{name}={_fmt(ref.descriptors[name])}"
                for name in key_descriptors
            )
            return "\n".join(
                (
                    f"Measured {label} reference: "
                    f"{Chem.MolToSmiles(ref.mol, isomericSmiles=True)}",
                    f"  measured pChEMBL={_fmt(ref.pchembl)}",
                    f"  properties: {properties}",
                    f"  functional_groups: {self._functional_signature(ref)}",
                    f"  sidechain_fragments: {self._sidechain_signature(ref)}",
                    f"  stereochemistry: {self._stereo_signature(ref)}",
                )
            )

        pair_lines = [
            "\n".join(
                (
                    f"COMPARISON {pair_id + 1}",
                    reference_line(active_ref, "active"),
                    reference_line(inactive_ref, "inactive"),
                )
            )
            for pair_id, (active_ref, inactive_ref, _score) in enumerate(pairs)
        ]
        system = (
            "You are an independent reviewer classifying a test compound's "
            "activity from measured analog evidence in one specified assay. "
            "You have not seen any earlier model outputs or similarity-only "
            "predictions. Weigh the structures, measured reference labels, "
            "assay context, and counter-evidence. Do not treat a single "
            "structural feature or a numerical cutoff as a guaranteed rule. "
            "Return only the requested JSON object."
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
{chr(10).join(f'  {name}={_fmt(query.descriptors[name])}' for name in key_descriptors)}

TRAINING CLASS COUNTS
active={counts['active']}, inactive={counts['inactive']}.

SAME-ASSAY REFERENCE COMPARISONS
{chr(10).join(pair_lines)}

QUESTION
Based on the assay context and these measured analogs, classify the test
compound as active or inactive. Explain which structural and measured
comparisons carry the most weight and address the strongest counter-evidence.
Choose a decisive class; do not return Uncertain.

OUTPUT (JSON only)
{{
  "choice": "active" or "inactive",
  "confidence": 0.0 to 1.0,
  "decisive_evidence": "the most relevant measured analog comparison",
  "counter_evidence": "the strongest reason for the other class",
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
        retrieval_similarity_fn: Callable[[Any, Any], float] | None = None,
        record_retrieval_similarity_fn: Callable[
            [MoleculeRecord, MoleculeRecord], float
        ]
        | None = None,
        include_retrieval_consistency: bool | None = None,
        retrieval_morgan_radius: int = 2,
    ) -> list[dict]:
        query = records[query_idx]
        context = TASK_CONTEXT.get(
            dataset, {"endpoint": "Binary activity classification.", "series": ""}
        )
        counts = Counter(records[idx].label for idx in train_idx)
        query_functional_signature = self._functional_signature(query)
        query_functional_counts = self._functional_group_counts(query)
        has_inactive_exocyclic_alkene = bool(
            query_functional_counts.get("aryl_methylene_carbocycle")
        ) and any(
            records[idx].label == "inactive"
            and "aryl_exocyclic_alkene"
            in self._functional_group_counts(records[idx])
            for idx in train_idx
        )
        methyl_groups = ("amine_methyl", "tertiary_amine")
        has_same_count_inactive_methyl = bool(
            any(query_functional_counts.get(name) for name in methyl_groups)
        ) and any(
            records[idx].label == "inactive"
            and any(
                query_functional_counts.get(name, 0)
                == self._functional_group_counts(records[idx]).get(name, 0)
                for name in methyl_groups
                if query_functional_counts.get(name, 0)
            )
            for idx in train_idx
        )
        query_halogens = self._halogen_count(query)
        assay_mmp_cards = (
            self.assay_terminal_halogen_mmp_cards(
                query,
                records,
                active_panel + inactive_panel,
            )
            if self.include_assay_mmp_contrast_card
            else []
        )
        mmp_reference_indices = {
            card["reference_index"] for card in assay_mmp_cards
        }
        same_halogen_active = any(
            self._halogen_count(records[idx]) == query_halogens
            for idx in active_panel
        )
        same_halogen_inactive = any(
            self._halogen_count(records[idx]) == query_halogens
            for idx in inactive_panel
        )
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

        def panel_line(ref_idx: int) -> str:
            ref = records[ref_idx]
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
            linker_text = (
                f"linker[{self._linker_type(ref)}]; "
                if self.include_linker_type
                else ""
            )
            if record_retrieval_similarity_fn is not None:
                retrieval_score_text = (
                    "retrieval_rank_score="
                    f"{_fmt(record_retrieval_similarity_fn(query, ref))}; "
                )
            elif retrieval_similarity_fn is not None:
                retrieval_score_text = (
                    "retrieval_rank_score="
                    f"{_fmt(retrieval_similarity_fn(query.retrieval_fingerprint, ref.retrieval_fingerprint))}; "
                )
            else:
                retrieval_score_text = ""
            reference_id_text = (
                f"ref_index={ref_idx}; "
                if ref_idx in mmp_reference_indices
                else ""
            )
            return (
                f"- {reference_id_text}"
                f"{ref.label}: pChEMBL={_fmt(ref.pchembl)}; "
                f"{auxiliary_text}"
                f"similarity={_fmt(tanimoto(query.morgan, ref.morgan))}; "
                f"{retrieval_score_text}"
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
                f"{linker_text}"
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
        if self.include_same_scaffold_table:
            question_block += """
When SAME-SCAFFOLD MEASURED REFERENCES are present, compare the test with the
closest rows first. A different-scaffold reference should not override a
clear same-scaffold measured analog merely because of a broad prevalence
trend; explain any disagreement explicitly.
"""
        if self.include_local_site_support:
            question_block += """
When LOCAL-SITE SUPPORT is present, distinguish direct measurements from
analogical extrapolation. A reference is direct local support only when the
test's exact R-group value at a variable site was measured in that class. A
different R-group value or a core edit is not equivalent to the test's local
change. If the active class has no direct match and the closest active analog
requires a core edit or a different substituent, state that explicitly before
placing the test on the active side. The table is not a vote; do not count
reference rows.
"""
        if self.include_constitutional_isomers:
            question_block += """
When SAME-FORMULA CONSTITUTIONAL ISOMERS are present, compare how the measured
label changes with connectivity or attachment position at constant atom
composition. A regioisomer pair is stronger local evidence for a positional
effect than a broad series trend. Do not copy a reference label when the test
has a different placement unless the local comparison supports that transfer.
"""
        if has_same_count_inactive_methyl:
            question_block += """
When amine_methyl counts differ, compare cumulative N-methylation explicitly.
A second N-methyl is not automatically a minor tolerated change: require a
measured active reference with the same N-methyl count before assuming that
the additional methylation retains activity.
When tertiary_amine counts differ, compare measured references with the same
count and hydrogen-bond-donor status. If the only same-count measured analog
is inactive, do not assume that an additional N-alkylation is tolerated just
because the added group is small.
If the test's tertiary_amine count is higher than every active reference and
equals a measured inactive analog, while no active reference has that same
count, use inactive as the local default. Override it only with a direct active
analog that shares the count, not merely because the added alkyl group is
small.
"""
        if self.include_functional_group_neighbors:
            question_block += """
When FUNCTIONAL-GROUP MATCHED REFERENCES are present, compare each exact query
group with its nearest measured analogs before extrapolating from a different
group. Hydroxyl and methoxy are not interchangeable: evaluate the measured
hydroxyl series and the measured methoxy series separately. Prefer labels and
pChEMBL values at the same or neighboring scaffold position, and state when the
closest same-group analog disagrees with the broad class contrast.
"""
        if self.include_pharmacophore_neighbors:
            question_block += """
When a 3D PHARMACOPHORE NEAREST NEIGHBORS table is present, use it only as
spatial support for or against a structural interpretation. Do not replace
the measured panel with a pharmacophore-distance vote, and explicitly explain
when a close 3D match disagrees with a close 2D analog.
"""
        if query_functional_counts.get("aryl_exocyclic_alkene"):
            question_block += """
The test has an aryl exocyclic alkene. Treat that rigid unsaturated attachment
as a distinct local linker type, not as a minor bond-order change from a
single-bond alkyl analog. If no measured active reference shares an aryl
exocyclic alkene, do not infer active status by interpolating from a single-
bond alkyl neighbor. Use inactive as the local default unless a measured
active reference or a direct stereochemical comparison supports activity for
this exact linker type.
"""
        if (
            query_functional_counts.get("aryl_methylene_carbocycle")
            and has_inactive_exocyclic_alkene
        ):
            question_block += """
The test connects a carbocycle to the aryl ring through a saturated methylene.
Do not merge this linker with an exocyclic alkene or arylidene analog merely
because they differ by two hydrogens. Saturation can change shape and activity,
and a measured inactive dehydrated alkene does not establish that the saturated
methylene is inactive. Compare the saturated O-linked and direct-carbon
carbocycle analogs separately, and state why the linker's hybridization and
geometry place the test on one side of the local class boundary.
"""
        if query_halogens:
            question_block += f"""
The test carries {query_halogens} halogen atom(s). When HALOGEN PATTERN
REFERENCES are present, compare total halogen count and substitution pattern
across the full active and inactive panels, not only the same-scaffold rows. A
same-count active reference is positive evidence for that halogen pattern even
when its linker differs; a same-count inactive is counter-evidence. Here
same_count_active={str(same_halogen_active).lower()} and
same_count_inactive={str(same_halogen_inactive).lower()}. Do not infer active
status from a one-halogen count difference when no active reference shares the
test count. Conversely, do not discard a measured active halogen pattern only
because its linker differs. State which exact-count references and which
one-halogen-delta same-scaffold reference dominate, and why.
"""
        if query_functional_counts.get("aryl_hydroxyl"):
            question_block += """
When the test has a terminal hydroxyl, do not merge it with a methoxy analog
as one generic O-substituent class. A phenolic hydroxyl is a hydrogen-bond
donor and can retain activity when the corresponding methoxy is inactive.
Compare the nearest H analog, the measured hydroxyl/donor context, and the
methoxy analog separately; state explicitly whether donor status explains the
local class change.
"""
        if query_functional_counts.get("aliphatic_hydroxyl"):
            question_block += """
The test has an aliphatic terminal hydroxyl. Compare it with measured
hydroxymethyl, aminomethyl, and methoxymethyl analogs sharing the same scaffold
before treating the hydroxyl as an active donor. Do not transfer the active
phenolic-hydroxyl behavior to an aliphatic alcohol, and do not infer activity
merely from the O atom. If several close small polar terminal analogs are
inactive and no active reference shares the aliphatic hydroxyl, state why the
test differs before placing it active.
"""
        if self.include_linker_type:
            question_block += """
Compare linker_type for the test and those references. O-linker, carbonyl,
alkyl-linker, direct-carbon, and unsaturated-direct attachments can have
opposite activity even when the terminal ring is similar. Prefer measured
same-scaffold references with the test's linker_type over a broad trend.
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
measured activity can provide stronger local evidence than a broader
size/lipophilicity trend. Use the supplied class definitions and compare
the closest measured sidechain values.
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
            if self.invariant_sidechain_neighbors:
                sidechain_guidance = (
                    "Ranks use multiset similarity of substituent fragments without "
                    "attachment-position labels. Examine attachment positions in the "
                    "full structures before transferring a measured class."
                )
            else:
                sidechain_guidance = (
                    "These references are ranked by similarity of their Murcko-core "
                    "substituent fragments, not by overall molecule similarity. Use "
                    "the measured pChEMBL values of the closest sidechains to judge "
                    "whether the test's exact substituent is closer to the active "
                    "or inactive local series."
                )
            sidechain_block = f"""
SIDECHAIN NEAREST NEIGHBORS (training references only)
{sidechain_guidance}
{self._sidechain_neighbors(query, records, train_idx, invariant=self.invariant_sidechain_neighbors)}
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

        same_scaffold_block = (
            f"""
SAME-SCAFFOLD MEASURED REFERENCES (training references only)
These references share the test's exact Murcko scaffold. Use them before a
broad class-prevalence contrast. A different-scaffold reference is weaker
local evidence unless the structural change it isolates is explicit.
{self._same_scaffold_neighbors(query, records, train_idx)}
"""
            if self.include_same_scaffold_table
            else ""
        )
        local_site_support_block = (
            f"""
{self._local_site_support_evidence(query, records, train_idx)}
"""
            if self.include_local_site_support
            else ""
        )
        retrieval_consistency_block = ""
        show_retrieval_consistency = (
            self.include_retrieval_consistency
            if include_retrieval_consistency is None
            else include_retrieval_consistency
        )
        if show_retrieval_consistency:
            panel_refs = active_panel + inactive_panel
            retrieval_similarity = retrieval_similarity_fn or tanimoto
            active_weight = sum(
                max(
                    retrieval_similarity(
                        query.retrieval_fingerprint,
                        records[idx].retrieval_fingerprint,
                    ),
                    1e-6,
                )
                for idx in active_panel
            )
            inactive_weight = sum(
                max(
                    retrieval_similarity(
                        query.retrieval_fingerprint,
                        records[idx].retrieval_fingerprint,
                    ),
                    1e-6,
                )
                for idx in inactive_panel
            )
            total_weight = active_weight + inactive_weight
            active_share = (
                active_weight / total_weight if total_weight else 0.5
            )
            nearest_idx = (
                max(
                    panel_refs,
                    key=lambda idx: retrieval_similarity(
                        query.retrieval_fingerprint,
                        records[idx].retrieval_fingerprint,
                    ),
                )
                if panel_refs
                else None
            )
            nearest_score = (
                retrieval_similarity(
                    query.retrieval_fingerprint,
                    records[nearest_idx].retrieval_fingerprint,
                )
                if nearest_idx is not None
                else None
            )
            nearest_text = (
                f"{nearest_idx}:{records[nearest_idx].label}:"
                f"{_fmt(nearest_score)}"
                if nearest_idx is not None
                else "none"
            )
            retrieval_share_name = (
                "retrieval_score_share"
                if retrieval_similarity_fn is not None
                else "similarity_weighted_neighbor_share"
            )
            retrieval_method_note = (
                f"The panel was ranked with a Morgan radius-{retrieval_morgan_radius} "
                "Tanimoto score whose bit "
                "weights were fitted from active/inactive frequencies in this "
                "training fold. This score has no active/inactive direction: it "
                "only ranks structural references, is not an activity probability, "
                "and must not determine the answer. The displayed ordinary "
                "similarity remains Morgan radius-2 Tanimoto; the separate "
                "training-fold retrieval rank score is used only for reference ranking."
                if retrieval_similarity_fn is not None
                else ""
            )
            retrieval_consistency_block = f"""
RETRIEVAL CONSISTENCY CHECK (descriptive, not a class rule)
{retrieval_method_note}
{retrieval_share_name}: active={_fmt(active_share)}, inactive={_fmt(1 - active_share)}
nearest_retrieved_reference: {nearest_text}
Use this only as a calibration check on the panel contrast. If the structural
comparison disagrees with this retrieval signal, name the specific local
structural change or measured positional evidence that justifies departing
from it. Otherwise, do not override the closest measured neighborhood with a
broad prevalence trend.
"""
        constitutional_isomer_block = (
            f"""
SAME-FORMULA CONSTITUTIONAL ISOMERS (training references only)
These measured references have the same molecular formula as the test but a
different connectivity or attachment position. Use them to test whether the
local positional change is activity-critical.
{self._constitutional_isomer_evidence(query, records, train_idx)}
"""
            if self.include_constitutional_isomers
            else ""
        )
        if (
            self.include_constitutional_isomers
            and self.strict_constitutional_isomers
        ):
            constitutional_isomer_block += """
STRICT POSITIONAL SCOPE: a same-formula isomer's label does not transfer across
a changed attachment position or connectivity. Use the isomer table to
identify which position is activity-critical, but require the test's actual
substitution/attachment pattern to match a measured reference before using
that reference's class. When a closer same-scaffold analog has a different
attachment pattern, do not let a same-formula active isomer override that
local positional mismatch merely because the formula matches.
When a functional group appears in several analogs, compare its attachment
site as well as its count. An analog bearing that group on a different ring
or position is evidence about a different change, not a measured control for
the test's site. Identify any additional substitutions that differ at the
same time and weigh both active and inactive examples before deciding.
"""
        functional_group_neighbor_block = (
            f"""
FUNCTIONAL-GROUP MATCHED REFERENCES (training references only)
Each subsection is the nearest measured set containing one exact functional
group found in the test. Use same-group evidence before extrapolating from a
different functional group.
{self._functional_group_neighbor_evidence(query, records, train_idx)}
"""
            if self.include_functional_group_neighbors
            else ""
        )
        pharmacophore_neighbor_block = (
            f"""
3D PHARMACOPHORE NEAREST NEIGHBORS (training references only)
Rows are ranked by deterministic ETKDG/MMFF labeled atom-pair distance
similarity. This is supporting spatial evidence for hydrogen-bond donor,
acceptor, hydrophobic, and aromatic contacts. It is not a measured binding
pose, an activity probability, or a class rule; the LLM must still compare the
full structures and measured labels.
{self._pharmacophore_neighbor_evidence(query, records, train_idx)}
"""
            if self.include_pharmacophore_neighbors
            else ""
        )
        halogen_pattern_block = (
            f"""
HALOGEN PATTERN REFERENCES (training references only)
Rows labeled same_count_active/inactive have the test's exact total halogen
count. The last row is the closest same-scaffold reference with a one-halogen
delta. Compare substitution position and linker context before transferring a
class.
{self._halogen_pattern_evidence(query, records, train_idx)}
"""
            if self._halogen_count(query)
            else ""
        )
        assay_mmp_contrast_block = (
            """
EXACT SAME-ASSAY TERMINAL-HALOGEN MATCHED PAIRS
Each line compares the query with a reference already present in the selected
panel. The two isomeric molecular graphs become identical after removing one
terminal halogen from the stated side. The reference label is measured in this
task; the query label is unknown. A single pair is local evidence, not a
universal halogen-activity rule. Weigh it against the full active/inactive
panel and the strongest counter-evidence.
"""
            + "\n".join(
                (
                    f"- ref_index={card['reference_index']}; "
                    f"measured_label={card['measured_reference_label']}; "
                    f"query has one additional terminal {card['halogen']}"
                    if card["direction"] == "query_has_extra"
                    else (
                        f"- ref_index={card['reference_index']}; "
                        f"measured_label={card['measured_reference_label']}; "
                        f"reference has one additional terminal {card['halogen']}"
                    )
                )
                for card in assay_mmp_cards
            )
            + "\n"
            if assay_mmp_cards
            else ""
        )
        if assay_mmp_cards:
            question_block += """
The exact matched-pair card describes one observed local comparison. Do not
copy its measured label or assume the halogen change has the same effect in
other scaffolds; use the remaining measured evidence to judge whether it
applies to this query.
"""

        query_auxiliary_line = (
            f"auxiliary_measurements: "
            f"{describe_auxiliary(dataset, query.auxiliary)}\n"
            if self.include_auxiliary
            else ""
        )
        threshold = task_label_cutoff(dataset)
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
apply the target assay's threshold to them mechanically.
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
        series_scope = (
            "The active and inactive panels share a chemical series. "
            if self.assume_shared_series else
            "The active and inactive references may belong to different chemical "
            "series. Assess which references are structurally comparable to the "
            "test before interpreting their measured activity. "
        )
        system = (
            "You are a medicinal chemist performing a class-contrast analysis. "
            + series_scope
            + "Identify "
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
        if (
            self.include_constitutional_isomers
            and self.strict_constitutional_isomers
        ):
            system += (
                " Same-formula constitutional isomers are positional controls, "
                "not interchangeable label transfers: a changed attachment "
                "site must be supported by measured positional evidence."
            )
        counts = Counter(records[idx].label for idx in train_idx)
        prior_block = (
            f"""
TRAINING PRIOR
active={counts['active']}, inactive={counts['inactive']}. This is only a
calibration prior; the class contrast below is the primary evidence.
"""
            if self.include_class_prior
            else ""
        )
        class_contrast_block = (
            "CLASS-CONSISTENT STRUCTURAL FEATURES (training references only)\n"
            "These are descriptive prevalence differences, not a decision rule. The test\n"
            "value is shown as 0/1.\n"
            + self._class_contrast_features(query, records, train_idx)
            if self.include_class_contrast_features else ""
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

{prior_block}
{auxiliary_block}

{exact_block}

NEAREST ACTIVE REFERENCES
{chr(10).join(panel_line(i) for i in active_panel) or '- none'}

NEAREST INACTIVE REFERENCES
{chr(10).join(panel_line(i) for i in inactive_panel) or '- none'}

{same_scaffold_block}

{local_site_support_block}

{constitutional_isomer_block}

{retrieval_consistency_block}

{functional_group_neighbor_block}
{pharmacophore_neighbor_block}
{halogen_pattern_block}

{assay_mmp_contrast_block}

{class_contrast_block}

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
interpolation and use the dataset's stated activity threshold as a calibration
check. If no threshold is given, use the measured reference labels for class
comparison. Do not invent a value when the panel has no measurements. Keep
the rationale under 120 words.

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
        local_analog_block = ""
        if self.include_local_analogs:
            local_analog_block = (
                "LOCAL MCS TEST-REFERENCE DIFFERENCES (training references only)\n"
                "Each row explicitly separates the shared MCS core from fragments present only\n"
                "in the test or only in that reference. This is descriptive evidence; use it to\n"
                "check whether a selected pair actually preserves the relevant local site.\n"
                + self._local_analog_evidence(query, records, train_idx, limit=6)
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

EXACT-CONSTITUTION REFERENCES
{self._exact_constitution_evidence(query, records, train_idx)}

LOCAL MATCHED PAIRS (ranked by pair similarity and test proximity)
Each pair has one active and one inactive member. The pair direction is
measured evidence, not a vote. Select the pair whose structural difference
best matches the test's local relationship to the two members.
{self._matched_pair_evidence(query, records, train_idx, limit=6, include_topology=self.include_topology, pair_similarity_floor=self.local_pair_similarity_floor)}

{local_analog_block}

QUESTION
Which local pair is most relevant to the test? Does the test resemble the
active or inactive member of that pair? Use the smallest structural change,
the shared scaffold/terminal group, stereochemistry, and measured pChEMBL.
Do not count pair directions or rely on broad class prevalence. A pair is
relevant only when the same scaffold and the same local site remain intact;
otherwise substituent identity, position, or halogen count alone must not
become a rule. If the test's local change is not represented by any pair,
return "Uncertain" rather than forcing a class. When an exact-constitution
reference is present but has a different stereochemical assignment, do not
treat it as an exact analog.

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
            f"classify it at the task's {threshold:g} threshold. Return only JSON."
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
threshold is {threshold:g}. Similarity alone is not a potency estimate; identify the
local structural change that explains the measured values.
{chr(10).join(ref_line(idx) for idx in refs)}

QUESTION
Estimate the test compound's pChEMBL from the local analog series. Then
classify it as active if the estimate is above {threshold:g} and inactive if below.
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
        attempts = []
        for attempt in range(2):
            call = {}
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_panel_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs) or ""
                call = dict(getattr(self.llm, "last_call", None) or {})
                if call.get("finish_reason") not in (None, "stop", "length"):
                    last_error = f"response ended with finish_reason={call['finish_reason']}"
                    attempts.append({"call": call, "accepted": False, "error": last_error})
                    continue
                if call.get("truncated"):
                    last_error = (
                        "response was truncated at max_tokens; return only the "
                        "complete JSON object and omit repeated analysis"
                    )
                    attempts.append({"call": call, "accepted": False, "error": last_error})
                    if attempt == 0:
                        current = messages + [
                            {
                                "role": "user",
                                "content": (
                                    "Return one complete JSON object under 500 "
                                    "tokens. Do not repeat the prompt, do not "
                                    "enumerate all references, and keep the "
                                    "rationale under 80 words."
                                ),
                            }
                        ]
                    continue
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
                        confidence = float(parsed["confidence"])
                    except (KeyError, TypeError, ValueError, OverflowError):
                        confidence = float("nan")
                    if isinstance(parsed.get("confidence"), bool) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                        last_error = "confidence must be a finite number between 0 and 1"
                    else:
                        parsed["confidence"] = confidence
                        attempts.append({"call": call, "accepted": True, "error": None})
                        return FinalChoice(
                            label=str(parsed["choice"]),
                            confidence=confidence,
                            parsed=parsed,
                            raw_response=raw,
                            call=call,
                            parsed_ok=True,
                            attempts=attempts,
                        )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                call = dict(getattr(self.llm, "last_call", None) or {})
            attempts.append({"call": call, "accepted": False, "error": last_error})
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
            attempts=attempts,
        )

    def adjudicate(self, messages: list[dict], *, tag: str) -> FinalChoice:
        raw = ""
        last_error = None
        current = messages
        attempts = []
        for attempt in range(2):
            call = {}
            try:
                kwargs = dict(
                    messages=current,
                    temperature=self.temperature,
                    tag=f"{tag}_adjudicate_a{attempt}",
                    max_tokens=self.max_tokens,
                )
                if self.use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                raw = self.llm.chat(**kwargs) or ""
                call = dict(getattr(self.llm, "last_call", None) or {})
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
                        call=call,
                        parsed_ok=True,
                        attempts=attempts + [
                            {"call": call, "accepted": True, "error": None}
                        ],
                    )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                call = dict(getattr(self.llm, "last_call", None) or {})
            attempts.append(
                {"call": call, "accepted": False, "error": last_error}
            )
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
            attempts=attempts,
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
                raw = self.llm.chat(**kwargs) or ""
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
        similarity_mode: str = "morgan",
    ) -> str:
        query = records[query_idx]
        sim_a = _pair_retrieval_similarity(query, records[active_ref], similarity_mode)
        sim_i = _pair_retrieval_similarity(query, records[inactive_ref], similarity_mode)
        if sim_a == sim_i:
            return "Uncertain"
        return "A" if sim_a > sim_i else "B"

    @staticmethod
    def no_llm_pchembl_choice(
        records: list[MoleculeRecord],
        query_idx: int,
        dataset: str,
        active_ref: int,
        inactive_ref: int,
        similarity_mode: str = "morgan",
    ) -> tuple[str, float | None]:
        query = records[query_idx]
        a = records[active_ref]
        i = records[inactive_ref]
        if a.pchembl is None or i.pchembl is None:
            return PairwiseReferenceJudge.no_llm_choice(
                records, query_idx, active_ref, inactive_ref, similarity_mode
            ), None
        sim_a = _pair_retrieval_similarity(query, a, similarity_mode)
        sim_i = _pair_retrieval_similarity(query, i, similarity_mode)
        denominator = sim_a + sim_i
        if denominator <= 0:
            return "Uncertain", None
        estimate = (sim_a * a.pchembl + sim_i * i.pchembl) / denominator
        return ("A" if estimate >= task_label_cutoff(dataset) else "B"), estimate

    @staticmethod
    def panel_controls(
        records: list[MoleculeRecord],
        dataset: str,
        query_idx: int,
        active_panel: list[int],
        inactive_panel: list[int],
        similarity_fn: Callable[[Any, Any], float] | None = None,
    ) -> dict[str, Any]:
        """Compute label-free controls using exactly the displayed panel.

        These label-free estimates describe the retrieved references and never
        assign or alter the LLM classification.
        """
        query = records[query_idx]
        similarity = similarity_fn or tanimoto
        members = [
            (
                idx,
                records[idx].label,
                similarity(
                    query.retrieval_fingerprint,
                    records[idx].retrieval_fingerprint,
                ),
            )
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
            cutoff = task_label_cutoff(dataset)
            pchembl_label = "active" if pchembl_estimate > cutoff else "inactive"
            pchembl_confidence = min(abs(pchembl_estimate - cutoff), 1.0)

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
