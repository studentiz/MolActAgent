# MolActAgent tutorial

Use MolActAgent when you have measured compounds from an assay and need to decide which related candidates to test next. Start with the measurements you already have and bring the candidate structures you want to assess. Review the measured comparisons before you commit sample or bench time.

- [Prepare your own assay data](#use-your-own-data)
- [See a worked cell-assay example](https://studentiz.github.io/MolActAgent/cell-assay.html)
- [Try the offline example](#replay-a-complete-prediction)
- [Run a live prediction on assay data](#run-a-live-molecular-prediction)
- [Use pairwise references](#pairwise-reference-profile)
- [Review an inconclusive CDK2 prediction](#optional-worked-example)
- [Classify numeric tables with the Iris example](#iris-tutorial-for-numeric-tables)
- [Find commands, configuration and Python interfaces](tutorial-reference.md)

<a name="3-the-big-idea-in-three-sentences"></a>

## Predict from SMILES

SMILES is a text representation of a chemical structure. This walkthrough starts with a small offline replay that uses synthetic activity labels and scripted replies to show how the current decision rule works. The command line and Python use `unified_v7_final_r5_noextra_two_votes` by default. [Default policy and rationale](design.md#default-v7-profile)

<a name="1-what-you-need-before-you-start"></a>
<a name="2-getting-molactagent-onto-your-computer"></a>
<a name="2-installing-molactagent"></a>

### Install the example environment

This example uses Git and Python 3.12. The v0.9.1 tag supplies the input files, saved responses and pinned chemistry dependencies.

```bash
git clone --branch v0.9.1 https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

In Windows PowerShell, run the same clone and `cd` commands, then use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe -m pip` in place of `python -m pip` and `.\.venv\Scripts\molactagent.exe` in place of `molactagent`. Paste each multiline command as one line, removing the trailing backslashes.

Run the examples from the `MolActAgent` folder. The package supports Python 3.10–3.12. For numeric tables alone, install with `python -m pip install -e .` in an active environment. [Optional readers and development setup](tutorial-reference.md#development-and-tests)

### Replay a complete prediction

Run this command from the repository root after installing the example environment. Choose a fresh output directory for each replay.

```bash
molactagent molecular \
  --reference examples/v7-voting/reference.csv \
  --test examples/v7-voting/query.csv \
  --id-column id \
  --replay examples/v7-voting/responses.json \
  --output-dir v7-voting-replay
```

The example records 1-butanol (`Q1`) as active and diethyl ether (`Q2`) as inactive. Replay uses the supplied inputs and saved replies without connecting to an API.

### Read a molecular prediction

1. Open `v7-voting-replay/report.html` and select `Q1` (1-butanol). Two active and three inactive judgments put this candidate on the shortlist under the default rule.
2. Select `Q2` (diethyl ether). One active and four inactive judgments give an inactive result. This example has no follow-up comparisons.
3. Inspect `v7-voting-replay/predictions.json`. `run.profile` and `run.policy` identify the effective profile, and each decision contains the votes and final label.

To replay the same inputs and recorded policy from Python, use the example below from the repository root.

```python
from pathlib import Path

import pandas as pd

from molactagent._molecular_recording import ReplayClient
from molactagent.molecular import MolecularClassifier

case = Path("examples/v7-voting")
client = ReplayClient(case / "responses.json")
classifier = MolecularClassifier(client, **client.settings)
classifier.fit(pd.read_csv(case / "reference.csv"), id_column="id")
results = classifier.predict(pd.read_csv(case / "query.csv"), id_column="id")
assert [(row.identifier, row.label) for row in results] == [("Q1", "active"), ("Q2", "inactive")]
```

[Report guide](reports.md#reports-from-smiles)

## Run a live molecular prediction

<a name="bring-your-own-smiles"></a>

### Use your own data

Put the following files in the project folder. The references should share an endpoint and comparable assay conditions. [Install MolActAgent](#install-the-example-environment)

| File | Contents |
| --- | --- |
| `reference.csv` | Columns `id,smiles,label` for measured compounds, including both `active` and `inactive` labels. |
| `query.csv` | Columns `id,smiles` for the candidate structures. |
| `assay.txt` | The endpoint, conditions, units and label rules. State both rules when active and inactive have separate cutoffs. |

Use unique IDs and isomeric SMILES when the stereochemistry is known. An optional `name` column identifies compounds in the report. A `pchembl` column can supply numeric reference evidence with `--pchembl-column pchembl`. The optional `measurement` and `source_url` columns display original values and source links. Keep candidate measurements in a separate file for checking the predictions afterward. [Molecular input options](tutorial-reference.md#molecular-cli)

<a name="5-setting-up-your-llm-your-ai-service"></a>

### Use a live model

Live predictions use a service that supports OpenAI-compatible Chat Completions. The service receives the assay description and selected compound data. Create a local settings file.

```bash
molactagent init-config --path llm_config.jsonc
```

In `llm_config.jsonc`, enter the service's `api_key`, API root `base_url` and `model_name`. Keep the settings file private. [Credentials, profiles, and local services](tutorial-reference.md#model-and-api-configuration)

### Run your own candidate batch

With the three input files and model configuration in place, run the molecular classifier.

```bash
molactagent molecular \
  --reference reference.csv --test query.csv \
  --id-column id --endpoint @assay.txt \
  --llm-config llm_config.jsonc \
  --record assay-responses.json --output-dir assay-output
```

Open `assay-output/report.html` to review the predictions and cited measurements. The default `unified_v7_final_r5_noextra_two_votes` profile compares each candidate with references from both classes, applies the two-vote activity threshold, and runs any eligible local comparisons. [Effective defaults](design.md#default-v7-profile) The CLI also writes `predictions.json`. For an inconclusive result, the report gives the reason and the CLI returns exit code `4` after writing both outputs.

To resume an interrupted run, repeat the original command with `--resume`. Keep the input files, settings, output directory and recording path. Each `compound-*.json` under `.molactagent` holds a completed decision. Use new output and recording paths for an independent run.

## Further molecular examples

### Run the published cell assay

This retrospective example shows why a fluorinated candidate was shortlisted in a PPAR-alpha cell assay. Its published measurement was held back until after the prediction. To reproduce the decisions offline, replay the saved replies with the earlier `adaptive` configuration used in the report.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --molecular-profile adaptive \
  --replay examples/cell-assay/responses.json --output-dir cell-assay-replay
```

A fresh live assessment of that case also uses an explicit `adaptive` profile.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --id-column id --endpoint @examples/cell-assay/endpoint.txt \
  --molecular-profile adaptive \
  --llm-config llm_config.jsonc \
  --record cell-assay-live-responses.json --output-dir cell-assay-live
```

The new results are written to `cell-assay-live/report.html` and may differ from the recorded run. [Published report](https://studentiz.github.io/MolActAgent/cell-assay.html) · [Adaptive retrieval design](design.md#adaptive-retrieval-and-independent-review)

<a id="pairwise-reference-profile"></a>

### Use the pairwise reference profile

This live example uses the bundled cell assay to show separate comparisons
against pairs of measured active and inactive compounds.

```bash
molactagent molecular \
  --reference examples/cell-assay/reference.csv \
  --test examples/cell-assay/query.csv \
  --id-column id --endpoint @examples/cell-assay/endpoint.txt \
  --molecular-profile pairwise --pair-count 3 \
  --llm-config llm_config.jsonc \
  --record pairwise-responses.json --output-dir pairwise-output
```

The report shows the structures and measured classes in each selected pair,
the LLM's choice and its cited reasoning. It records uncertain or failed
calls separately. The result is `Inconclusive` if too few judgments supply a
class or the weighted class totals tie. References must come from the same
assay and conditions. [How pairwise decisions work](design.md#pairwise-reference-comparisons)

<a id="optional-worked-example"></a>

### Understand an abstention in the CDK2 example

The recorded CDK2 case illustrates why a decision can remain inconclusive even when all planned model calls return valid replies. It has four references from human CDK2 inhibition assay `CHEMBL897015` and one query, `Q1`, an alias for `CHEMBL392776`. The assay file defines active as IC₅₀ at or below 100 nM (pChEMBL ≥ 7) and inactive as IC₅₀ at or above 10,000 nM (pChEMBL ≤ 5). The query CSV supplies its ID and SMILES. [ChEMBL assay](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL897015) · [Query compound](https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL392776) · [Example files](../examples/cdk2)

```bash
molactagent molecular \
  --reference examples/cdk2/reference.csv \
  --test examples/cdk2/query.csv \
  --id-column id \
  --pchembl-column pchembl \
  --endpoint @examples/cdk2/endpoint.txt \
  --llm-config llm_config.jsonc \
  --molecular-profile panel --temperature 0 --max-tokens 16384 \
  --record cdk2-responses.json \
  --output-dir cdk2-output
```

The release recording returned `Inconclusive`. Four judgments explicitly chose `Uncertain` and one voted `active`, with zero failures. The engine needed at least three usable class votes out of five. Exit code `4` signals an inconclusive prediction after the CLI has written the full HTML and JSON. A fresh live run may return different judgments. [CDK2 report](https://studentiz.github.io/MolActAgent/cdk2-report.html)

The close active reference `CHEMBL232557` measured 87 nM, near the 100 nM cutoff. At the same site in `Q1`, a bromine takes the place of the terminal hydroxyl group. The nearest inactive reference, `CHEMBL50`, measured 40,000 nM. All four references are halogen-free, so the effect of the OH-to-Br substitution remains a question for measurement.

### Replay a recorded run

To replay a live run, pass its original CSVs and the response file created with `--record` to `--replay`. The recording supplies the assay description, column names and settings. Replay checks the original files, the RDKit version and the rebuilt model requests. Use a fresh output path.

v0.9.1 supports compatible schema 2 recordings from the v0.8.1 and v0.8.2 panel, focused, adaptive and pairwise profiles and from the documented earlier releases. Earlier recordings retain their original reference-selection policy. [Replay design](design.md#replay-molecular-decisions)

The historical phenol example uses synthetic labels to illustrate a structure comparison. v0.7.0 accepts its v0.5.0 schema 2 recording in the pinned environment.

```bash
molactagent molecular \
  --reference examples/molecular/reference.csv \
  --test examples/molecular/query.csv \
  --replay examples/molecular/responses.json \
  --output-dir molecular-output
```

Open `molecular-output/report.html` to compare 4-fluorophenol with p-cresol and benzyl alcohol. For a schema 1 recording made with v0.4.1, use that release, its dependencies, and the original command options. [Historical teaching report](https://studentiz.github.io/MolActAgent/molecular-example.html)

### Use the Python interface

Use `MolecularClassifier` to access the reference comparisons and judgments in a notebook or script. [Molecular Python example](tutorial-reference.md#molecular-classifier)

## Iris tutorial for numeric tables

<a name="4-a-tour-of-the-iris-flower-example"></a>

The feature-table engine works with numeric measurements or descriptors. In this example, `reference.csv` contains 24 flowers labeled as `setosa`, `versicolor`, or `virginica`. The six test flowers have the same four sepal and petal measurements without species labels. The JSON descriptions explain each measurement and the label. The background file gives the model context for the comparison. [Iris example files](../examples/iris_flowers)

<a name="6-step-1--validate-the-data"></a>

### Validate the inputs

Run validation before paying for a prediction. The check reads the tables and reports problems with IDs, labels, features, and descriptions without calling a model.

```bash
molactagent validate \
  --reference examples/iris_flowers/reference.csv \
  --test examples/iris_flowers/test.csv \
  --label-column species --id-column flower_id --k 3 \
  --feature-descriptions examples/iris_flowers/feature_descriptions.json \
  --background @examples/iris_flowers/background.txt
```

<a name="7-step-2--run-the-classification-default-mode"></a>

### Run the classification

Reuse `llm_config.jsonc` from the live example, or create and fill one in with `molactagent init-config`. This command writes a batch report and the predicted species.

```bash
molactagent run \
  --reference examples/iris_flowers/reference.csv \
  --test examples/iris_flowers/test.csv \
  --label-column species --id-column flower_id --task classification --k 3 \
  --feature-descriptions examples/iris_flowers/feature_descriptions.json \
  --background @examples/iris_flowers/background.txt \
  --llm-config llm_config.jsonc \
  --output-dir iris-output
```

<a name="8-reading-the-default-outputs"></a>

### Read the batch outputs

Open `iris-output/summary.csv` for the labels and `iris-output/interpretability.html` for the vote and feature evidence. `interpretability.md` gives a text version. The labels are predictions for the six queries. A run can emit `Inconclusive` if there are no usable comparisons or the votes are too close. [Output formats and fields](tutorial-reference.md#numeric-table-outputs)

<a name="9-adding-per-sample-reports"></a>

### Adding per-sample reports

Add `--per-sample` to save HTML, Markdown, and JSON for each query. HTML or Markdown requests a separate narrative from the model. For structured evidence only, use `--per-sample --per-sample-format json`. To open a saved classification record in the named-compound viewer, add the report context described in the report guide. [Export a saved record](reports.md#export-your-own-saved-classification)

<a name="10-how-molactagent-handles-multi-class"></a>

### How multi-class predictions work

For each query, the numeric engine selects nearby candidate classes. In the Iris example it may compare two species or all three. Each comparison uses one reference row from each candidate class and the query's feature values. The engine checks the model's response against numerical evidence and combines the weighted votes. Inspect the candidate classes and vote evidence when judging a prediction. [Candidate selection, cost, and scores](tutorial-reference.md#how-numeric-classification-works)

<a name="16-using-molactagent-from-python"></a>
<a name="161--sklearn-style-estimators-molactagentclassifier-molactagentregressor"></a>

### Classify a numeric table in Python

The bundled loader prepares arrays with consistent feature columns. Pass feature names, descriptions, and background from the loader to preserve that context in the comparisons.

```python
import molactagent as ma

iris = ma.datasets.load_iris_flowers()
config = ma.load_llm_config("llm_config.jsonc")
classifier = ma.MolActAgentClassifier(
    llm_config=config,
    feature_names=iris.feature_names,
    feature_descriptions=iris.feature_descriptions,
    background=iris.background,
    k=3,
)
classifier.fit(iris.X_train, iris.y_train)
print(classifier.predict(iris.X_test))
print(classifier.classes_)
print(classifier.predict_proba(iris.X_test))

for sample_id, result in zip(iris.test_index, classifier.predict_full(iris.X_test)):
    print(sample_id, result.label, result.confidence, result.candidate_classes)
```

`predict_proba` returns weighted-vote shares in `classes_` order. Read them as evidence scores. The estimator reuses its most recent predictions when called again on the same batch. For reports and file-oriented processing from Python, use `run_classification`. [Estimator and pipeline examples](tutorial-reference.md#python-interfaces)

## Reference and troubleshooting

- <a name="13-bringing-your-own-data"></a>Prepare your own feature tables, descriptions, and labels. [Numeric table inputs](tutorial-reference.md#numeric-table-inputs)
- <a name="14-the-full-cli-reference"></a>Look up commands and flags. [Command-line reference](tutorial-reference.md#command-line-reference)
- <a name="12-pipe-friendly-mode-using-molactagent-inside-other-tools"></a>Read a table from standard input and send structured results to another tool. [Using the CLI in scripts](tutorial-reference.md#using-the-cli-in-scripts)
- <a name="162--compound-chemistry-smiles--molactagent-in-one-call"></a>Build numeric features from SMILES for the feature-table classifier. [SMILES to numeric features](tutorial-reference.md#smiles-to-numeric-features)
- <a name="163--downstream-analysis-loocv-baselines-calibration-attribution"></a>Inspect batches, calibration, or results on your own measured data. [Downstream analysis](tutorial-reference.md#downstream-analysis)
- <a name="15-common-error-messages"></a><a name="17-faq"></a>Resolve input, model, and replay errors. [Troubleshooting](tutorial-reference.md#troubleshooting)

<a name="11-predicting-continuous-values-regression"></a>

### Experimental regression example

The experimental numeric-table backend can predict continuous values. The Penguins example uses bill and flipper measurements to estimate body mass. Remove the text `species` column from the CSVs before using the CLI.

```python
from pathlib import Path

import pandas as pd

source = Path("examples/penguins")
target = Path("penguins-input")
target.mkdir(exist_ok=True)
for filename in ("reference.csv", "test.csv"):
    table = pd.read_csv(source / filename)
    table.drop(columns="species").to_csv(target / filename, index=False)
```

Validate the resulting files. To run a prediction, use the same arguments with `molactagent run` and add `--task regression --llm-config llm_config.jsonc --output-dir penguins-output`.

```bash
molactagent validate \
  --reference penguins-input/reference.csv \
  --test penguins-input/test.csv \
  --target-col body_mass_g --id-column sample_id \
  --feature-descriptions examples/penguins/feature_descriptions.json \
  --background @examples/penguins/background.txt
```

Inspect the estimated value and evidence range when present. A refused prediction means the engine withheld an estimate. In Python, `ma.datasets.load_penguins()` prepares the tables. [Regression API and outputs](tutorial-reference.md#experimental-regression) · [Current regression scope](experimental-regression.md)
