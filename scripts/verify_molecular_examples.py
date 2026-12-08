"""Replay the published examples and check the decisions and standalone reports."""

import base64
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PNG = re.compile(rb'(?<=src="data:image/png;base64,)[A-Za-z0-9+/=]+')


def check(name, report, expected_exit, nimages):
    inputs = ROOT / "examples" / name
    with TemporaryDirectory() as tmp:
        output = Path(tmp)
        command = [
            sys.executable, "-m", "molactagent", "molecular",
            "--reference", str(inputs / "reference.csv"), "--test", str(inputs / "query.csv"),
            "--replay", str(inputs / "responses.json"), "--output-dir", str(output),
        ]
        if name == "v7-voting":
            command.extend(("--id-column", "id"))
        run = subprocess.run(command, cwd=ROOT, check=False)
        assert run.returncode == expected_exit, (name, run.returncode)
        predictions = json.loads((output / "predictions.json").read_text(encoding="utf-8"))["predictions"]
        if name != "molecular":
            live = json.loads((inputs / "predictions.json").read_text(encoding="utf-8"))["predictions"]
            assert predictions == live
        else:
            row, = predictions
            assert (row["identifier"], row["label"]) == ("Q1", "active")
            assert [r["reference"] for r in row["references"]] == ["A2", "A1", "A3", "I3", "I2", "I1"]
            assert [v["label"] for v in row["judgments"]] == ["active"] * 5
            assert (row["decision"]["decisive"], row["decision"]["required"]) == (5, 3)
            shown = {r["position"] for r in row["evidence_references"]}
            assert all(set(v["evidence"]["reference_ids"]) <= shown for v in row["judgments"])
        html = (output / "report.html").read_bytes()
        images = PNG.findall(html)
        assert len(images) == nimages
        assert all(base64.b64decode(img, validate=True).startswith(b"\x89PNG\r\n\x1a\n") for img in images)
        expected = (ROOT / "docs" / report).read_bytes()
        # Platform-specific Cairo encoders can produce different PNG bytes.
        assert PNG.sub(b"[PNG]", html) == PNG.sub(b"[PNG]", expected)
        print(f"Verified {name} decisions, structures and report.")


def verify_v7_docs():
    import shlex
    from molactagent import __version__
    from molactagent.config import MOLECULAR_MAX_TOKENS
    from molactagent._molecular_profiles import DEFAULT_MOLECULAR_PROFILE, V7
    from molactagent.molecular import MolecularClassifier

    doc = (ROOT / "docs/design.md").read_text(encoding="utf-8")
    expected_rows = [
        ("Molecular profile", f"`{DEFAULT_MOLECULAR_PROFILE}`"),
        ("Reference cap per class", f"{V7.neighbors}, reduced to {V7.small_panel_neighbors} for at most {V7.small_task_limit} structures including the query"),
        ("Initial panel judgments", str(V7.repeats)),
        ("Active vote threshold", f"{V7.active_votes} valid active judgments"),
        ("Subsequent reviews", "Eligible halogen deletion and stereochemical comparisons"),
        ("External reference sources", "None"),
        ("Concurrent model calls", str(V7.workers)),
        ("Temperature and maximum output tokens", f"{MolecularClassifier(None).temperature:g} and {MOLECULAR_MAX_TOKENS:,}"),
        ("Default HTTP attempt timeout and retries", f"{V7.timeout:g} seconds and {V7.max_retries} retries"),
    ]
    assert V7.halogen_deletion and V7.stereochemical_review and not V7.external_references
    block = doc.split("<!-- v7-defaults:begin -->", 1)[1].split("<!-- v7-defaults:end -->", 1)[0]
    table = [tuple(cell.strip() for cell in row.split("|")[1:-1]) for row in block.strip().splitlines()[2:]]
    assert table == expected_rows, "The documented default configuration differs from the package."

    tutorial = (ROOT / "docs/tutorial.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    site = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    for surface in (tutorial, readme):
        assert V7.name in surface and __version__ in surface
    reference = (ROOT / "docs/tutorial-reference.md").read_text(encoding="utf-8")
    assert V7.name in reference
    assert __version__ in site and 'href="https://github.com/studentiz/MolActAgent/blob/main/docs/design.md"' in site

    command_blocks = [re.findall(r"```bash\n(.*?)\n```", surface, flags=re.S) for surface in (readme, tutorial)]
    install_commands = [next(command for command in blocks if "git clone --branch" in command) for blocks in command_blocks]
    assert install_commands[0] == install_commands[1], "The README and tutorial setup commands differ."
    live_commands = [
        next(command for command in blocks if "--record assay-responses.json" in command)
        for blocks in command_blocks
    ]
    assert live_commands[0] == live_commands[1], "The README and tutorial live commands differ."
    tutorial_replay = next(
        command for command in command_blocks[1] if "--replay examples/v7-voting/responses.json" in command
    )
    with TemporaryDirectory() as tmp:
        argv = shlex.split(tutorial_replay.replace("\\\n", ""))
        assert argv.pop(0) == "molactagent"
        output = Path(tmp) / argv[argv.index("--output-dir") + 1]
        argv[argv.index("--output-dir") + 1] = str(output)
        subprocess.run([sys.executable, "-m", "molactagent", *argv], cwd=ROOT, check=True)
        result = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
        expected = json.loads((ROOT / "examples/v7-voting/predictions.json").read_text(encoding="utf-8"))
        assert result["predictions"] == expected["predictions"]
        assert result["run"]["policy"] == expected["run"]["policy"]
        assert PNG.sub(b"[PNG]", (output / "report.html").read_bytes()) == PNG.sub(
            b"[PNG]", (ROOT / "docs/v7-voting-report.html").read_bytes())
    code = next(block for block in re.findall(r"```python\n(.*?)\n```", tutorial, flags=re.S) if 'Path("examples/v7-voting")' in block)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    print("Verified V7 defaults, published commands, Python tutorial, and Pages report.")


if __name__ == "__main__":
    check("molecular", "molecular-example.html", 0, 9)
    check("cdk2", "cdk2-report.html", 4, 7)
    check("cell-assay", "cell-assay.html", 0, 40)
    verify_v7_docs()
