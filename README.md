<p align="center"><img src="docs/assets/logo.svg" alt="MolActAgent project mark" width="76" height="76"></p>

# MolActAgent

**An open-source AI agent for deciding which compounds to test next.** You have activity measurements for a few compounds and more candidates than you can assay. MolActAgent finds structurally similar compounds on both sides of your assay’s activity cutoff. A language model weighs their structural and physicochemical differences. For each candidate, you can see the prediction, inspect the experimental references, and judge which comparisons support taking it forward.

[![Release 0.8.2](https://img.shields.io/badge/release-0.8.2-20553d)](https://github.com/studentiz/MolActAgent/releases/tag/v0.8.2)
[![Software license MIT](https://img.shields.io/badge/license-MIT-37483f)](LICENSE)
[![Tests](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml)

[Project and film](https://studentiz.github.io/MolActAgent/) · [Open a complete assay report](https://studentiz.github.io/MolActAgent/cell-assay.html) · [Tutorial](docs/tutorial.md) · [Design](docs/design.md)

## What's new in v0.8.2

- Focused stereochemical comparisons now rank inactive analogs by matching the full set of terminal substituent fragments one-to-one. A shared fragment cannot be reused to make two compounds look like a stronger match than their complete substituent patterns support.
- This change affects reference selection only. The LLM still evaluates the assay-matched structures and measurements and supplies the final activity judgment.
- Existing `panel`, `focused`, `adaptive` and `pairwise` profiles remain available. Supported v0.8.1 recordings replay with their original reference-selection policy; v0.6.0 and v0.7.0 compatibility remains subject to the recorded inputs and matching RDKit version.

The cell-assay walkthrough explicitly selects `adaptive`; the pairwise examples explicitly select `pairwise`. The CLI and Python defaults remain `panel`.

[Complete changelog and previous releases](CHANGELOG.md)

<picture>
  <source media="(max-width: 672px)" srcset="docs/assets/assay-poster-mobile.png">
  <img src="docs/assets/assay-poster.png" alt="From seven compounds measured in one cell assay to the next assay list. Active R2 and inactive R5 provide a local comparison for candidate Q2. The chemist takes Q2 and Q4 forward in this retrospective example.">
</picture>

The figure follows a retrospective cell reporter assay. The agent saw seven measured reference classes and four candidate structures. The example includes the four held-back measurements, the exact inputs and the saved model responses. [Case data and sources](examples/cell-assay)

## Installation

Use Git and Python 3.12 for the tagged example environment. The package supports Python 3.10–3.12.

```bash
git clone --branch v0.8.2 https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

Run the commands below from the `MolActAgent` folder. [Windows setup](docs/tutorial.md#install-the-example-environment)

<a name="start-here"></a>
<a name="quick-start-with-smiles"></a>
<a name="use-your-own-data"></a>

## Start with your own assay

### Data requirements

Choose one assay and define the activity classes under the same conditions. The reference table is the source of measured evidence. Keep measurements from different endpoints, readouts or protocols in separate runs. Export the following files from your lab records. SMILES is the text representation of the compound structure.

| File | Contents |
| --- | --- |
| `reference.csv` | Columns `id,smiles,label`. Give each compound a unique ID and include measured examples of both `active` and `inactive`. |
| `query.csv` | Columns `id,smiles`. Give each candidate one row and a unique ID. |
| `assay.txt` | Describe what the assay measures, the units and conditions, and your rules for assigning labels. |

An optional `name` column makes reports easier to read. If your references have pChEMBL measurements, add a `pchembl` column and pass `--pchembl-column pchembl` to supply those values to the model. Use `measurement` for original values with units and `source_url` for links shown in the HTML reference records. [Molecular input options](docs/tutorial-reference.md#molecular-cli)

### Configuration

Create a settings file for your model provider.

```bash
molactagent init-config --path llm_config.jsonc
```

Open the file and fill in `api_key`, `base_url` (your provider's API root), and `model_name`. Keep the API key private. The service receives your assay description and selected compound evidence.

You can supply the connection fields through `MOLACTAGENT_API_KEY`, `MOLACTAGENT_BASE_URL`, and `MOLACTAGENT_MODEL` instead. If you use environment variables, you can omit `--llm-config` below. Values resolve per field in this order. Explicit CLI flags win, then environment variables, then the file. [Profiles, local models, and settings](docs/tutorial-reference.md#model-and-api-configuration)

<a name="command-line-usage"></a>

### Run a live prediction

Try the published cell assay with the API settings you just created. Run from the repository root.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --id-column id --endpoint @examples/cell-assay/endpoint.txt \
  --molecular-profile adaptive \
  --llm-config llm_config.jsonc \
  --record assay-responses.json --output-dir assay-output
```

To compare each query with three active/inactive reference pairs, use the
pairwise profile with the same assay files and API configuration:

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --id-column id --endpoint @examples/cell-assay/endpoint.txt \
  --molecular-profile pairwise --pair-count 3 \
  --llm-config llm_config.jsonc \
  --record pairwise-responses.json --output-dir pairwise-output
```

The report shows each active/inactive comparison and the model's cited
reasoning. The prediction JSON records the pair orientation and aggregation
details. [Pairwise design](docs/design.md#pairwise-reference-comparisons)
· [CLI options](docs/tutorial-reference.md#molecular-cli)

To use your own assay, replace the two CSV paths with `reference.csv` and `query.csv` and the endpoint with `@assay.txt`. Keep the assay description, structures and both experimental classes from the same endpoint. A live service receives the assay description and selected molecular evidence.

If interrupted, repeat the same command with `--resume`. Completed compounds are recovered from `assay-output/.molactagent/`. Keep this folder with your results while resuming. Choose fresh output and recording paths to start an independent run. [Input and service options](docs/tutorial-reference.md#molecular-cli)

### Read the chemistry behind the decision

Open `assay-output/report.html` to see which candidates to prioritize for measurement. Follow a citation to the reference structure and its measured class or value. Check whether the changed part of the structure was measured in an otherwise similar compound. A missing or conflicting comparison can help you choose a control to measure alongside the candidate.

The CLI also writes `assay-output/predictions.json` with decisions, references, individual judgments, and call metadata. `Inconclusive` can mean a missing reference class or too few usable or agreeing judgments. The report gives the reason. The command returns exit code `4` for an inconclusive query and still writes both outputs. Keep `assay-responses.json` with the input files to replay the recorded calls. [Report guide](docs/reports.md#reports-from-smiles)

### Run the same assessment from Python

Use the same input files and configuration from a script or notebook. The result records expose the references, individual judgments, and reason for an inconclusive decision.

```python
from pathlib import Path

import pandas as pd

import molactagent as ma
from molactagent.molecular import MolecularClassifier

reference = pd.read_csv("reference.csv", dtype=str, keep_default_na=False)
query = pd.read_csv("query.csv", dtype=str, keep_default_na=False)
config = ma.load_llm_config("llm_config.jsonc", max_tokens=16384)
classifier = MolecularClassifier(
    ma.build_llm_client(config),
    endpoint=Path("assay.txt").read_text(encoding="utf-8").strip(),
    profile="pairwise",
    pair_count=3,
    temperature=config.temperature,
    max_tokens=config.max_tokens,
)
classifier.fit(reference, id_column="id")

for result in classifier.predict(query, id_column="id"):
    print(result.identifier, result.label, result.reason)
```

[More Python options](docs/tutorial-reference.md#python-interfaces)

## Quick start with numeric tables

If you already have numeric measurements or descriptors for each row, use the numeric-table engine for two or more classes. Put the same feature columns in both files, add a label column to the reference file, and use IDs unique across both tables. The bundled Iris files demonstrate three classes. Validate the files first without contacting a model, then run a prediction with your settings.

```bash
molactagent validate \
  --reference examples/iris_flowers/reference.csv \
  --test examples/iris_flowers/test.csv \
  --label-column species --id-column flower_id

molactagent run \
  --reference examples/iris_flowers/reference.csv \
  --test examples/iris_flowers/test.csv \
  --label-column species --id-column flower_id --task classification \
  --feature-descriptions examples/iris_flowers/feature_descriptions.json \
  --background @examples/iris_flowers/background.txt \
  --llm-config llm_config.jsonc --output-dir iris-output
```

Open `iris-output/summary.csv` for labels and `interpretability.html` for the vote and feature evidence. Use `--per-sample --per-sample-format json` for a detailed record per query. From Python, use `MolActAgentClassifier` for `fit`, `predict`, vote shares through `predict_proba`, and evidence through `predict_full`. Use `run_classification` to write the same batch reports as the CLI. [Iris and Python walkthrough](docs/tutorial.md#iris-tutorial-for-numeric-tables) · [Numeric inputs and outputs](docs/tutorial-reference.md#numeric-table-inputs)

## Architecture

The molecular engine uses fingerprint similarity to retrieve neighbors from both measured classes. The language model compares these references with the candidate in the context of the assay. The agent checks the response and its reference identifiers, then combines the usable judgments. The numeric engine selects candidate classes using nearby rows. Each comparison includes one row per candidate class. The language model interprets the measurements, and the engine checks the cited values before counting its class vote. [Design notes](docs/design.md)

<a name="reproduce-the-report-offline"></a>

## When the evidence is inconclusive

Follow a public CDK2 assay example with the included input tables and the same live command pattern. The recorded result illustrates how an inconclusive decision can point to a useful next measurement. You can open the report or replay the saved responses with the pinned environment. [Worked example](docs/tutorial.md#optional-worked-example) · [CDK2 report](https://studentiz.github.io/MolActAgent/cdk2-report.html)

The historical teaching example uses synthetic labels to illustrate a structure comparison. v0.7.0 can replay its v0.5.0 schema 2 recording with matching inputs and RDKit. [Offline commands](docs/tutorial.md#replay-a-complete-prediction) · [Historical teaching report](https://studentiz.github.io/MolActAgent/molecular-example.html)

## Interactive chemical evidence reports

The saved-record viewer for numeric classifications shows the prediction, supporting and opposing comparisons, and the original decision record. Try it offline with the included illustrative data.

```bash
python examples/evidence_report/render.py
```

Open `examples/evidence_report/outputs/evidence_report.html` in a browser. To render your own saved record, add `report_context` and pass it to `ma.render_html_report`. [Saved record and context schema](docs/reports.md#export-your-own-saved-classification)

## Documentation and development

- Look up flags and exit codes, pipe structured output, and troubleshoot inputs or API settings. [Tutorial reference](docs/tutorial-reference.md)
- Explore continuous targets through the experimental numeric regression interface. [Experimental regression](docs/experimental-regression.md)
- Follow the development setup for optional readers and Conda. [Development and tests](docs/tutorial-reference.md#development-and-tests) · [Contributing](CONTRIBUTING.md)

Run the offline tests from an active environment at the repository root.

```bash
python -m pip install -e ".[chem,test]"
python -m pytest -q -m "not real_llm"
```

## License

The software is available under the MIT license. The cell-assay and CDK2 examples attribute their ChEMBL records and state the applicable data terms. [Cell-assay attribution](examples/cell-assay) [Software license](LICENSE) · [Example data](examples/cdk2/README.md) · [Citation information](CITATION.cff)
