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
        if name == "offline-molecular":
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


def verify_default_docs():
    import shlex
    from molactagent import __version__
    from molactagent.config import MOLECULAR_MAX_TOKENS
    from molactagent._molecular_profiles import DEFAULT_POLICY
    from molactagent.molecular import MolecularClassifier

    reference = (ROOT / "docs/tutorial-reference.md").read_text(encoding="utf-8")
    expected_rows = [
        ("References per class", f"Up to {DEFAULT_POLICY.neighbors}. Up to {DEFAULT_POLICY.small_panel_neighbors} when the query and eligible references total at most {DEFAULT_POLICY.small_task_limit} structures."),
        ("Planned initial judgments", str(DEFAULT_POLICY.repeats)),
        ("Parallel model calls", str(DEFAULT_POLICY.workers)),
        ("Temperature and maximum output tokens", f"{MolecularClassifier(None).temperature:g} and {MOLECULAR_MAX_TOKENS:,}"),
        ("Timeout per HTTP attempt and additional retries", f"{DEFAULT_POLICY.timeout:g} seconds and {DEFAULT_POLICY.max_retries} retries"),
        ("Reference source", "The supplied reference table"),
    ]
    section = reference.split("### Default molecular settings", 1)[1].split("### Numeric CLI", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]
    table = [tuple(cell.strip() for cell in row.split("|")[1:-1]) for row in rows]
    assert table == expected_rows, "The documented default settings differ from the package."

    tutorial = (ROOT / "docs/tutorial.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    site = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert __version__ in readme and __version__ in changelog
    assert "releases/tag/v" not in readme + tutorial + site
    assert 'href="https://github.com/studentiz/MolActAgent/blob/main/docs/design.md"' in site

    command_blocks = [re.findall(r"```bash\n(.*?)\n```", surface, flags=re.S) for surface in (readme, tutorial)]
    clone_command = "git clone https://github.com/studentiz/MolActAgent.git"
    install_commands = [next(command for command in blocks if clone_command in command) for blocks in command_blocks]
    assert install_commands[0] == install_commands[1], "The README and tutorial setup commands differ."
    live_commands = []
    for blocks in command_blocks:
        command = next(command for command in blocks if "--record assay-responses.json" in command)
        live_commands.append(command[command.index("molactagent molecular"):].strip())
    assert live_commands[0] == live_commands[1], "The README and tutorial live commands differ."
    tutorial_replay = next(
        command for command in command_blocks[1] if "--replay examples/offline-molecular/responses.json" in command
    )
    with TemporaryDirectory() as tmp:
        argv = shlex.split(tutorial_replay.replace("\\\n", ""))
        assert argv.pop(0) == "molactagent"
        output = Path(tmp) / argv[argv.index("--output-dir") + 1]
        argv[argv.index("--output-dir") + 1] = str(output)
        subprocess.run([sys.executable, "-m", "molactagent", *argv], cwd=ROOT, check=True)
        result = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
        expected = json.loads((ROOT / "examples/offline-molecular/predictions.json").read_text(encoding="utf-8"))
        assert result["predictions"] == expected["predictions"]
        assert result["run"]["policy"] == expected["run"]["policy"]
        report = (output / "report.html").read_text(encoding="utf-8")
        assert "Software demonstration" in report
        assert "Prioritize for measurement" not in report
        assert PNG.sub(b"[PNG]", (output / "report.html").read_bytes()) == PNG.sub(
            b"[PNG]", (ROOT / "docs/offline-molecular-report.html").read_bytes())
    code = next(block for block in re.findall(r"```python\n(.*?)\n```", tutorial, flags=re.S) if 'Path("examples/offline-molecular")' in block)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    print("Verified default settings, published commands, Python tutorial, and demonstration report.")


if __name__ == "__main__":
    check("molecular", "molecular-example.html", 0, 19)
    check("cdk2", "cdk2-report.html", 4, 13)
    check("cell-assay", "cell-assay.html", 0, 88)
    verify_default_docs()
