"""Structure-only rooted-halogen-site comparison for a MolActAgent pilot."""

from __future__ import annotations

import itertools
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

HALOGENS = {"F", "Cl", "Br", "I"}


def rooted_sites(mol: Chem.Mol) -> list[int]:
    return [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() in HALOGENS]


def rooted_site_fingerprints(mol: Chem.Mol, site_indices: list[int]) -> list[Any]:
    return [
        AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=3, nBits=4096, fromAtoms=[site_index]
        )
        for site_index in site_indices
    ]


def compare_rooted_sites(query_fps: list[Any], reference_fps: list[Any]) -> dict[str, Any]:
    """Return the maximum one-to-one site match, normalized by max site count."""
    if not query_fps or not reference_fps:
        return {"score": 0.0, "matches": [], "query_sites": len(query_fps), "reference_sites": len(reference_fps)}
    matrix = [
        [DataStructs.TanimotoSimilarity(qfp, rfp) for rfp in reference_fps]
        for qfp in query_fps
    ]
    best_score = -1.0
    best: list[tuple[int, int, float]] = []
    if len(query_fps) <= len(reference_fps):
        assignments = (
            (tuple(range(len(query_fps))), cols)
            for cols in itertools.permutations(range(len(reference_fps)), len(query_fps))
        )
    else:
        assignments = (
            (query_ids, reference_ids)
            for query_ids in itertools.combinations(range(len(query_fps)), len(reference_fps))
            for reference_ids in itertools.permutations(range(len(reference_fps)))
        )
    for query_ids, reference_ids in assignments:
        pairs = [
            (qidx, ridx, matrix[qidx][ridx])
            for qidx, ridx in zip(query_ids, reference_ids)
        ]
        score = sum(item[2] for item in pairs) / max(len(query_fps), len(reference_fps))
        if score > best_score:
            best_score, best = score, pairs
    return {
        "score": best_score,
        "matches": [
            {"query_site": qidx + 1, "reference_site": ridx + 1, "similarity": sim}
            for qidx, ridx, sim in best
        ],
        "query_sites": len(query_fps),
        "reference_sites": len(reference_fps),
    }


def build_site_block(query: Any, records: list[Any], ref_indices: list[int], query_idx: int) -> tuple[str, dict[str, Any]] | None:
    query_sites = rooted_sites(query.mol)
    if len(query_sites) < 2:
        return None
    if not any(
        len(rooted_sites(records[ref_idx].mol)) >= 2
        for ref_idx in ref_indices
        if ref_idx != query_idx
    ):
        return None
    query_fps = rooted_site_fingerprints(query.mol, query_sites)
    rows = []
    for ref_idx in ref_indices:
        if ref_idx == query_idx:
            raise ValueError("The held-out query cannot enter its site-reference block.")
        ref = records[ref_idx]
        ref_sites = rooted_sites(ref.mol)
        ref_fps = rooted_site_fingerprints(ref.mol, ref_sites)
        match = compare_rooted_sites(query_fps, ref_fps)
        rows.append({
            "reference_id": f"C{ref_idx + 1:02d}",
            "label": ref.label,
            "query_site_count": match["query_sites"],
            "reference_site_count": match["reference_sites"],
            "score": match["score"],
            "matches": match["matches"],
        })
    rows.sort(key=lambda row: (-row["score"], row["reference_id"]))
    if not any(row["reference_site_count"] for row in rows):
        return None

    lines = [
        "ROOTED HALOGEN-SITE COMPARISON (training-reference structures only)",
        "Each local fingerprint is rooted at one F/Cl/Br/I atom and includes its radius-3 molecular neighborhood. Sites are paired one-to-one to maximize structural overlap; unmatched sites contribute zero and the score is normalized by the larger site count.",
        "This score measures local structural resemblance only. It is not an activity probability or a directional rule. Compare it with the full scaffold and the measured class of each same-assay reference.",
        f"TEST: {len(query_sites)} halogen-rooted local sites.",
    ]
    for row in rows:
        pairs = ",".join(
            f"Q{pair['query_site']}-R{pair['reference_site']}:{pair['similarity']:.3f}"
            for pair in row["matches"]
        ) or "no rooted-site match"
        lines.append(
            f"{row['reference_id']} measured_class={row['label']}; "
            f"query/reference sites={row['query_site_count']}/{row['reference_site_count']}; "
            f"rooted_local_similarity={row['score']:.3f}; site_pairs={pairs}"
        )
    audit = {
        "query_id": f"C{query_idx + 1:02d}",
        "query_site_count": len(query_sites),
        "query_site_atom_indices": query_sites,
        "references": rows,
    }
    return "\n".join(lines), audit
