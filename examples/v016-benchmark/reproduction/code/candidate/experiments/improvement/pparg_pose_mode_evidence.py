#!/usr/bin/env python3
"""Build label-blind, receptor-resolved pose-ensemble evidence for PPARγ.

This describes docking uncertainty and residue proximity. It does not use
assay labels, estimate activity, or convert Vina scores to experimental
affinity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from meeko import PDBQTMolecule, RDKitMolCreate


KEY_RESIDUES = (289, 323, 449, 473)
RECEPTORS = ("5Y2O", "5YCP")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _heavy_atom_coordinates(mol, pose_index: int) -> np.ndarray:
    conf = mol.GetConformer(pose_index)
    atom_indices = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    return np.asarray(
        [conf.GetAtomPosition(index) for index in atom_indices], dtype=float
    )


def _pose_metrics(pose_path: Path, summary_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "ok":
        raise ValueError(f"Docking result is not successful: {summary_path}")
    vina_scores = [float(score) for score in summary["vina_scores_kcal_mol"]]
    posed = RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule.from_file(str(pose_path)))[0]
    if posed.GetNumConformers() != len(vina_scores):
        raise ValueError(f"Pose/score count mismatch for {pose_path}")
    coordinates = [
        _heavy_atom_coordinates(posed, index)
        for index in range(posed.GetNumConformers())
    ]
    top = coordinates[0]
    rmsds_to_top = [
        float(np.sqrt(np.mean(np.sum((coords - top) ** 2, axis=1))))
        for coords in coordinates[: min(5, len(coordinates))]
    ]
    return {
        "top_pose_scores_kcal_mol": vina_scores[:5],
        "top1_minus_top2_score_gap_kcal_mol": (
            vina_scores[1] - vina_scores[0] if len(vina_scores) > 1 else None
        ),
        "top1_to_top2_heavy_atom_rmsd_A": (
            rmsds_to_top[1] if len(rmsds_to_top) > 1 else None
        ),
        "median_top5_heavy_atom_rmsd_to_top1_A": float(np.median(rmsds_to_top)),
        "top5_heavy_atom_rmsd_to_top1_A": rmsds_to_top,
        "pose_count": len(vina_scores),
        "seed": summary["settings"].get("seed"),
    }


def build_evidence(docking_dir: Path, features_csv: Path) -> dict:
    with features_csv.open(newline="", encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise ValueError(f"No molecule rows in {features_csv}")

    molecules = {}
    for row in source_rows:
        sample_id = row["sample_id"]
        receptor_data = {}
        for receptor in RECEPTORS:
            base = f"{receptor.lower()}_"
            pose_path = docking_dir / receptor / sample_id / "poses.pdbqt"
            summary_path = docking_dir / receptor / sample_id / "docking_summary.json"
            if not pose_path.is_file() or not summary_path.is_file():
                raise FileNotFoundError(f"Missing pose output for {receptor}/{sample_id}")
            residue_data = {}
            for residue in KEY_RESIDUES:
                prefix = f"{base}residue_{residue}_"
                residue_data[str(residue)] = {
                    "contact_frequency_top5": float(row[f"{prefix}contact_frequency"]),
                    "hetero_proximity_frequency_top5": float(
                        row[f"{prefix}hetero_proximity_frequency"]
                    ),
                    "nearest_hetero_distance_A": float(
                        row[f"{prefix}polar_distance_A"]
                    ),
                }
            receptor_data[receptor] = {
                **_pose_metrics(pose_path, summary_path),
                "consensus_contact_count_top5": int(
                    float(row[f"{base}consensus_contact_count"])
                ),
                "key_residue_proximity": residue_data,
                "source_pose_sha256": sha256(pose_path),
                "source_summary_sha256": sha256(summary_path),
            }
        molecules[sample_id] = receptor_data

    return {
        "schema": "molactagent.pparg_pose_mode_evidence.v1",
        "evidence_scope": "label-blind pose uncertainty and residue proximity",
        "activity_labels_used": False,
        "warning": (
            "Vina scores are docking scores, not experimental IC50 values. "
            "Close-approach frequencies do not establish hydrogen bonds or binding. "
            "5Y2O and 5YCP are separate receptor structures and are not pooled as "
            "replicate measurements."
        ),
        "sources": {
            "docking_dir": str(docking_dir),
            "features_csv": str(features_csv),
            "features_csv_sha256": sha256(features_csv),
        },
        "molecules": molecules,
    }


def _fmt(value, digits: int = 2) -> str:
    return "NA" if value is None else f"{float(value):.{digits}f}"


def format_compound_evidence(sample_id: str, evidence: dict) -> str:
    """Format one molecule's protein-pose summary for an LLM prompt."""
    lines = [f"{sample_id} (predicted pose evidence; not measured affinity):"]
    for receptor in RECEPTORS:
        item = evidence["molecules"][sample_id][receptor]
        proximity = item["key_residue_proximity"]
        residues = []
        for number in KEY_RESIDUES:
            details = proximity[str(number)]
            residues.append(
                f"{number}:close-frequency="
                f"{details['hetero_proximity_frequency_top5']:.1f},"
                f"min={_fmt(details['nearest_hetero_distance_A'])}Å"
            )
        lines.append(
            f"  {receptor}: top Vina score={_fmt(item['top_pose_scores_kcal_mol'][0])} "
            f"kcal/mol; top1-top2 score gap="
            f"{_fmt(item['top1_minus_top2_score_gap_kcal_mol'])} kcal/mol; "
            f"top1-top2 pose RMSD={_fmt(item['top1_to_top2_heavy_atom_rmsd_A'])}Å; "
            f"top5 median pose RMSD to top1="
            f"{_fmt(item['median_top5_heavy_atom_rmsd_to_top1_A'])}Å; "
            f"key hetero-atom proximities: {'; '.join(residues)}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docking-dir", type=Path, required=True)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = build_evidence(args.docking_dir, args.features_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "molecules": len(evidence["molecules"]),
        "activity_labels_used": evidence["activity_labels_used"],
        "features_csv_sha256": evidence["sources"]["features_csv_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
