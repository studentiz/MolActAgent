"""Run the bundled, live v016 eight-task benchmark from a source checkout."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Dispatch to the v016 runner shipped with this public repository."""
    repository = Path(__file__).resolve().parent.parent
    runner = (
        repository
        / "examples"
        / "v016-benchmark"
        / "reproduction"
        / "reproduce.py"
    )
    if not runner.is_file():
        raise FileNotFoundError(
            "The v016 benchmark runner is included in the MolActAgent source "
            "checkout. Clone the repository and run this command there."
        )
    return subprocess.call(
        [sys.executable, "-B", str(runner), *sys.argv[1:]],
        cwd=runner.parent,
    )


if __name__ == "__main__":
    raise SystemExit(main())
