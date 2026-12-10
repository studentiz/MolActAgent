"""Run the bundled compound bioactivity walkthrough."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Dispatch to the reproducibility tutorial runner shipped with this repository."""
    repository = Path(__file__).resolve().parent.parent
    runner = (
        repository
        / "examples"
        / "bioactivity-tutorial"
        / "reproduction"
        / "reproduce.py"
    )
    if not runner.is_file():
        raise FileNotFoundError(
            "The worked bioactivity example is included in the MolActAgent source "
            "checkout. Clone the repository and run this command there."
        )
    return subprocess.call(
        [sys.executable, "-B", str(runner), *sys.argv[1:]],
        cwd=runner.parent,
    )


if __name__ == "__main__":
    raise SystemExit(main())
