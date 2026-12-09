"""Numerical features from the reference inputs of the frozen eight-task runs."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs

from pairwise_llm import FUNCTIONAL_PATTERNS, PairwiseReferenceJudge

ELEMENTS = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si")
LINKERS = (
    "none", "O-linker", "carbonyl", "unsaturated-direct", "alkyl-linker",
    "direct-carbon", "N-linker", "S-linker", "other",
)
FOCUSED_PAIR_COUNT = 3


def chemistry_features(record, stereo, fragments, linker):
    elements = Counter(atom.GetSymbol() for atom in record.mol.GetAtoms())
    rings = Counter(map(len, record.mol.GetRingInfo().AtomRings()))
    ring_elements = Counter(atom.GetSymbol() for atom in record.mol.GetAtoms() if atom.IsInRing())
    functional = PairwiseReferenceJudge._functional_group_counts(record)
    bonds = Counter(str(bond.GetBondType()) for bond in record.mol.GetBonds())
    centers = Counter(code for _, code in stereo)
    return [
        *record.descriptors.values(),
        *(elements[key] for key in ELEMENTS),
        *(ring_elements[key] for key in ("C", "N", "O", "S")),
        *(rings[size] for size in range(3, 10)),
        *(functional.get(key, 0) for key in FUNCTIONAL_PATTERNS),
        *(bonds[key] for key in ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")),
        *(centers[key] for key in ("R", "S", "?")),
        len(fragments),
        *(linker == key for key in LINKERS),
    ]


class ReferenceFeatures:
    def __init__(self, records, settings, panel_size):
        self.records = records
        self.panel_size = panel_size
        self.use_scaffold = settings["same_scaffold_table"]
        self.use_halogen = settings["halogen_deletion_view"]
        self.use_stereo = settings["stereo_gated_pair"]
        self.pair_strategy = settings["pair_strategy"]
        self.groups = np.array([record.canonical for record in records])
        self.constitutions = np.array([
            Chem.MolToSmiles(record.mol, isomericSmiles=False) for record in records
        ])
        self.labels = np.array([int(record.label == "active") for record in records])
        self.scaffolds = np.array([record.scaffold for record in records])
        self.halogens = np.array([PairwiseReferenceJudge._halogen_count(record) for record in records])
        self.potencies = np.array([record.pchembl for record in records], dtype=float)
        self.linkers = np.array([PairwiseReferenceJudge._linker_type(record) for record in records])
        stereo = [Chem.FindMolChiralCenters(record.mol, includeUnassigned=True, useLegacyImplementation=False)
                  for record in records]
        self.stereo = np.array([str(centers) for centers in stereo])
        self.fragments = [
            frozenset(signature.split(" | ")) if signature not in {"none", "unavailable"} else frozenset()
            for signature in map(PairwiseReferenceJudge._sidechain_signature, records)
        ]
        self.chemistry = np.array([
            chemistry_features(record, stereo[index], self.fragments[index], self.linkers[index])
            for index, record in enumerate(records)
        ], dtype=float)
        if not np.isfinite(self.chemistry).all():
            raise ValueError("Expected finite RDKit descriptors and structural counts.")

        morgan = [record.morgan for record in records]
        maccs = [record.maccs for record in records]
        self.similarity = np.array([
            DataStructs.BulkTanimotoSimilarity(vector, morgan) for vector in morgan
        ], dtype=float)
        self.maccs_similarity = np.array([
            DataStructs.BulkTanimotoSimilarity(vector, maccs) for vector in maccs
        ], dtype=float)
        self.ranked = np.argsort(-self.similarity, axis=1, kind="stable")
        self.fingerprints = np.hstack((
            np.array([np.asarray(vector, dtype=np.float32) for vector in maccs]),
            np.array([np.asarray(vector, dtype=np.float32) for vector in morgan]),
        ))
        self.structure = np.hstack((self.chemistry, self.fingerprints))
        self.reference_width = 13 + self.chemistry.shape[1]

    def ranked_references(self, query, pool):
        allowed = np.zeros(len(self.records), dtype=bool)
        allowed[pool] = True
        allowed &= self.groups != self.groups[query]
        ordered = self.ranked[query]
        return ordered[allowed[ordered]]

    def panel(self, ordered):
        return tuple(
            ordered[self.labels[ordered] == label][:self.panel_size]
            for label in (1, 0)
        )

    def reference_rows(self, query, references):
        count = len(references)
        measured = np.isfinite(self.potencies[references])
        same_constitution = self.constitutions[references] == self.constitutions[query]
        share_fragments = np.array([
            bool(self.fragments[query] & self.fragments[index]) for index in references
        ])
        return np.column_stack((
            np.ones(count),
            self.labels[references],
            self.similarity[query, references],
            self.maccs_similarity[query, references],
            (self.scaffolds[query] != "") & (self.scaffolds[references] == self.scaffolds[query]),
            same_constitution,
            (self.stereo[query] != "[]") & (self.stereo[references] == self.stereo[query]),
            self.linkers[references] == self.linkers[query],
            share_fragments,
            self.halogens[references] - self.halogens[query],
            measured,
            np.where(measured, self.potencies[references], 0.0),
            (self.stereo[query] != "[]") & same_constitution,
            self.chemistry[references] - self.chemistry[query],
        ))

    def padded(self, rows, count):
        padded = np.zeros((count, self.reference_width), dtype=float)
        padded[:len(rows)] = rows
        return padded.ravel()

    @lru_cache(maxsize=4096)
    def terminal_similarity(self, query, reference):
        return PairwiseReferenceJudge._terminal_similarity(self.records[query], self.records[reference])

    def stereo_rows(self, query, ordered):
        width = 2 + (2 + 2 * FOCUSED_PAIR_COUNT) * self.reference_width
        if not self.use_stereo:
            return np.zeros(width)
        active = ordered[self.labels[ordered] == 1]
        inactive = ordered[self.labels[ordered] == 0]
        exact = active[self.constitutions[active] == self.constitutions[query]]
        if not len(exact) or not len(inactive):
            return np.zeros(width)
        # Reproduce the recorded stereo comparison without invoking an LLM.
        near = max(inactive, key=lambda index: (
            bool(self.scaffolds[query]) and self.scaffolds[index] == self.scaffolds[query],
            self.terminal_similarity(query, index),
            self.similarity[query, index],
            -index,
        ))
        pair_indices = [int(exact[0]), int(near)]
        pairs = PairwiseReferenceJudge.select_pairs(
            self.records, int(query), sorted(ordered.tolist()), FOCUSED_PAIR_COUNT,
            strategy=self.pair_strategy,
        )
        pair_indices.extend(index for left, right, _ in pairs for index in (left, right))
        return np.concatenate((
            [1.0, self.terminal_similarity(query, near)],
            self.padded(self.reference_rows(query, np.asarray(pair_indices)), 2 + 2 * FOCUSED_PAIR_COUNT),
        ))

    def evidence(self, query, pool):
        ordered = self.ranked_references(query, pool)
        panels = self.panel(ordered)
        blocks = [self.chemistry[query]]
        for references in panels:
            rows = self.reference_rows(query, references)
            blocks.append(self.padded(rows, self.panel_size))
            blocks.append(rows.mean(axis=0) if len(rows) else np.zeros(self.reference_width))
        if self.use_scaffold or self.use_halogen:
            scaffold = self.scaffolds[query]
            same = ordered[self.scaffolds[ordered] == scaffold] if scaffold else ordered[:0]
            same_rows = self.reference_rows(query, same)
            halogen_focus = bool(len(same) and self.use_halogen
                                 and self.halogens[same[0]] > self.halogens[query])
            blocks.append(np.array([len(same), halogen_focus], dtype=float))
            blocks.append(self.padded(same_rows[:8], 8))
            blocks.append(same_rows.mean(axis=0) if len(same_rows) else np.zeros(self.reference_width))
        # The most similar matching constitution per class is an explicit
        # comparison even when it falls outside the main retrieved panel.
        for label in (1, 0):
            matches = ordered[
                (self.constitutions[ordered] == self.constitutions[query]) &
                (self.labels[ordered] == label)
            ][:1]
            blocks.append(self.padded(self.reference_rows(query, matches), 1))
        blocks.append(self.stereo_rows(query, ordered))
        return np.hstack(blocks)

    def verify_panel(self, query, pool, archived_row):
        active, inactive = self.panel(self.ranked_references(query, pool))
        saved = archived_row["panel_members"]
        if active.tolist() != saved["active"] or inactive.tolist() != saved["inactive"]:
            raise ValueError(f"Recorded panel membership differs for fold {query}.")
        for detail in archived_row["panel_controls"]["members"]:
            index = detail["index"]
            ref = self.records[index]
            if (ref.label != detail["label"] or ref.pchembl != detail["pchembl"]
                    or not np.isclose(self.similarity[query, index], detail["similarity"], atol=1e-12, rtol=0)):
                raise ValueError(f"Recorded evidence for reference {index} differs in fold {query}.")
        return active, inactive
