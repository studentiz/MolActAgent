"""Public names and defaults for molecular activity profiles."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DefaultMolecularPolicy:
    name: str = "default"
    neighbors: int = 8
    small_panel_neighbors: int = 4
    small_task_limit: int = 6
    repeats: int = 5
    active_votes: int = 2
    workers: int = 8
    timeout: float = 180.0
    max_retries: int = 3
    pair_count: int = 3
    force_panel_class: bool = True
    sidechain_evidence: bool = True
    sidechain_min_fragments: int = 4
    constitutional_isomers: bool = True
    linker_type: bool = False
    halogen_deletion: bool = True
    halogen_change_confidence: float = 0.50
    halogen_agreement_confidence: float = 0.60
    stereochemical_review: bool = True
    stereo_confidence: float = 0.60
    external_references: bool = False


DEFAULT_POLICY = DefaultMolecularPolicy()
DEFAULT_MOLECULAR_PROFILE = DEFAULT_POLICY.name
_LEGACY_DEFAULT_NAME = "unified_v7_final_r5_noextra_two_votes"
MOLECULAR_PROFILES = (DEFAULT_MOLECULAR_PROFILE, "panel", "focused", "adaptive", "pairwise")


def normalize_molecular_profile(profile: str) -> str:
    return DEFAULT_MOLECULAR_PROFILE if profile == _LEGACY_DEFAULT_NAME else profile


def normalize_molecular_policy(policy):
    if isinstance(policy, dict) and policy.get("name") == _LEGACY_DEFAULT_NAME:
        return {**policy, "name": DEFAULT_MOLECULAR_PROFILE}
    return policy
