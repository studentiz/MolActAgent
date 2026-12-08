"""Concrete dataset loaders.

Each loader resolves its files relative to the *project root* (the
parent directory of the ``molactagent`` package). This is the right
thing for editable installs and for the bundled examples; for users
who installed the package from a wheel without the ``examples/``
directory, the loaders raise ``FileNotFoundError`` with an explicit
"the dataset lives in the source repo, not the installed wheel"
note.
"""

from __future__ import annotations

import pathlib


def _project_root() -> pathlib.Path:
    """Resolve the project root by walking up from this file.

    Layout:
        <root>/molactagent/datasets/_loaders.py
        <root>/examples/

    Editable installs preserve this layout; wheel installs do not
    ship the examples directory. The loaders raise a
    descriptive error in the latter case.
    """
    return pathlib.Path(__file__).resolve().parent.parent.parent


def _missing_dataset_msg(path: pathlib.Path, hint: str) -> str:
    return (
        f"Bundled dataset path not found: {path}\n"
        f"Hint: {hint}\n"
        f"This dataset ships with the MolActAgent source repository "
        "but is not part of the wheel install. To make the bundled "
        "examples available, clone the project repository and install "
        "it editably (`pip install -e .` from the checkout). See the "
        "project README for installation details."
    )


# ── iris flowers (multi-class classification) ─────────────────────


def load_iris_flowers():
    """Load the bundled iris-flowers classification example.

    Returns a :class:`~molactagent.pp.tabular.TabularBundle` with:

    - ``X_train, y_train`` (the reference set; ~12 rows × 3
      species).
    - ``X_test, y_test`` (4-6 held-out flowers with known truth).
    - ``feature_descriptions``, ``background`` populated from the
      example's JSON / TXT files.
    - ``class_labels = ["setosa", "versicolor", "virginica"]``.
    """
    from .. import pp as _pp

    iris_dir = _project_root() / "examples" / "iris_flowers"
    if not iris_dir.exists():
        raise FileNotFoundError(_missing_dataset_msg(
            iris_dir,
            "Expected 'examples/iris_flowers/' next to the package "
            "source root.",
        ))
    return _pp.tabular.load_dataset(
        reference=iris_dir / "reference.csv",
        test=iris_dir / "test.csv",
        label_column="species",
        id_column="flower_id",
        feature_descriptions=iris_dir / "feature_descriptions.json",
        background=f"@{iris_dir / 'background.txt'}",
    )
