# Reading and exporting an evidence report

A MolActAgent report helps you evaluate an activity assessment and decide
what to measure next. Open `report.html` in a browser and start with three
questions.

1. **What did the run conclude?** Read the assigned class in the context
   of your assay. `Inconclusive` means the run could not support a class.
2. **Which measured compounds support that assessment?** Follow the
   citations to the reference structures and any supplied measurements
   and source links. Check which compounds were tested under comparable
   conditions and which features they share with your candidate.
3. **What points the other way, and what would help resolve it?** Read
   the opposing evidence and any missing comparison. If the model points to a
   substitution, for example, consider whether measuring an analog
   with just that change in the same assay would test the explanation.

[Reports from molecular structures](#reports-from-smiles) · [Reports from numeric tables](#reports-from-numeric-tables)

## Reports from SMILES

### Compare the candidates in a batch

The batch opens with the candidates grouped by predicted class. The table below keeps the original input order. Each row gives a class, the distinct reference count, cited analogs, a supporting observation and a limitation. The table counts usable class judgments, abstentions and failures. Each candidate’s detailed record also gives the separate active and inactive vote counts. Repeated judgments can use exactly the same measured compounds.

In the published PPAR-alpha report, open the fluorinated candidate (Q2) and follow its links to the chlorine-bearing active compound (R2) and the hydroxyl-bearing inactive compound (R5). Compare the structures and original EC₅₀ values. The published candidate measurements, held back until after prediction, are in a separate file. [Open the batch](https://studentiz.github.io/MolActAgent/cell-assay.html) · [Measured outcomes](../examples/cell-assay/outcomes.csv)

The **Run settings** section lists the comparison method. The result shows the final label and the details of the model judgments and any additional comparisons. Open `predictions.json` for the recorded settings.

### Inspect the molecular evidence

Open the standalone `report.html` in a browser. A single candidate opens
at **Prediction overview**, where you can read the predicted class and the
assay definition. For a batch, select a candidate in the opening table.

1. **Supporting and opposing evidence** presents the model’s recorded
   chemical interpretation with links to the cited compounds. If an
   additional comparison changes the class, read the initial interpretation
   and the final rationale together. **Other recorded interpretations**
   expands further judgments on the same outcome.
2. **Comparison explorer** lets you select a measured reference and put its
   structure next to the candidate. Follow the reference record for the input
   class, supplied measurement and source. Expand **Properties and structural
   features calculated for this report** to inspect values derived from the
   SMILES. Recorded pair comparisons also show both references and the local
   model judgment.
3. **Evidence aggregation** explains how the class was reached, shows the
   judgment counts and identifies any separate comparison that supplied the
   final class. Pairwise runs show the confidence-weighted class totals.
   `Inconclusive` leaves the activity class unresolved. Model scores are
   uncalibrated on a 0–1 scale.
4. Follow a judgment in the aggregation table to read its complete recorded
   evidence. **API and response log** shows available call outcomes,
   including failures, truncation and retries. **Reference records** links
   the comparisons back to structures, labels and supplied measurements.

The HTML works as a single local file. Keep `predictions.json` for the
structured predictions and `--record` output if you need to replay the run.
Rendering the molecular report uses the decision already in memory and
requires zero additional model calls.
[Molecular decision rules](design.md#from-comparisons-to-a-recommendation) · [SMILES tutorial](tutorial.md#predict-from-smiles)

### Understand the reference fields

| Field | How to read it |
| --- | --- |
| Reference ID and name | The CLI uses a supplied `--id-column` or generates row-based IDs. The optional `name` column gives a display name. Use the persistent ID to trace the compound to its source. |
| Class and pChEMBL | The class comes from the input label. A value supplied via `--pchembl-column` is numeric reference potency used in the model comparison. |
| `measurement` | Optional free text from the reference CSV, such as the original value with units and a comparison sign. It appears on the reference record for human review. |
| `source_url` | Optional HTTP(S) link from the reference CSV to the source for that reference. Follow it to check the assay, units and measurement. |
| Similarity and properties | Comparisons and descriptors calculated from the SMILES. Similarity helps locate close analogs and cannot establish that a measured activity transfers to the query. |

The CLI uses `measurement` and `source_url` only for display. The
model receives the supplied pChEMBL values as numeric potency evidence. The CSV and original source give the context for how
that potency was recorded. A molecular report can contain supplied
structures, measurements and model text, so review it before sharing.

### Read an independent review

The shortlist in a batch report links to the predicted active candidates
to consider first if the next assay is looking for actives. Open a
candidate to check the measured analogs, the structure change and any
comparison you could add to the next experiment.

For the adaptive profile, **Evidence aggregation** explains why the
initial reference-panel judgment led to an independent review and shows
which judgment supplied the final class. If the review abstained, read
the missing comparison in the judgment record. If its request failed,
the report identifies the retained panel decision and links to the call log.

### Replay a report or open an example

Replay a molecular recording with `--replay`, the matching RDKit version
and the original reference and query files. With `--output-dir`, the CLI
writes both `report.html` and `predictions.json`. An inconclusive
prediction exits with status 4 and writes both outputs. Version 0.11.4
can replay runs saved with 0.11.2 and 0.11.3. Preserve the original files and headers
for the input and request checks.
[Offline replay tutorial](tutorial.md#replay-a-complete-prediction) · [How replay checks a recording](design.md#replay-molecular-decisions)

- **Published assay example.** The CDK2 report shows an inconclusive
  result. **Evidence aggregation** shows one active, zero inactive,
  four abstained and zero failed judgments.
  [CDK2 case report](https://studentiz.github.io/MolActAgent/cdk2-report.html) · [Case files](../examples/cdk2/)
- **Synthetic teaching example.** Compare the hydroxyl
  attachment in 4-fluorophenol and p-cresol with the side-chain hydroxyl
  in benzyl alcohol. The input labels follow a teaching rule.
  [Hydroxyl teaching report](https://studentiz.github.io/MolActAgent/molecular-example.html)

## Reports from numeric tables

The feature-table engine records comparisons between rows of numeric
descriptors or measured properties. Each comparison, called a tuple,
contains the query and one reference per candidate class. The
interactive named-compound viewer displays a saved classification
record with the feature values and explanations available for review.
It renders offline and makes no model requests.
[How the numeric engine decides](feature-table-design.md#tuple-construction-and-assessment)

### Try the viewer offline

Install MolActAgent, then run this from the repository root. Open
`examples/evidence_report/outputs/evidence_report.html` in a browser
with JavaScript enabled. The included JSON uses synthetic labels,
scores and handwritten explanations to demonstrate the viewer.
[Installation guide](tutorial.md#install-molactagent) · [Example files](../examples/evidence_report/)

```bash
python examples/evidence_report/render.py
```

### Follow a feature-table decision

1. **Prediction overview** shows the assigned class, number of
   comparisons and aggregate evidence score. The score summarizes the
   class weight margin, size of the smallest candidate reference group
   and share of tuples that gave a class. It has no probability
   calibration. [Score details](feature-table-design.md#aggregation-and-result-fields)
2. **Supporting and opposing evidence** shows the saved decision basis,
   counter-evidence and uncertainty. If you supply names, the viewer
   expands recognized references in the displayed prose.
3. **Comparison explorer and chemical feature comparison** show a
   selected tuple, its interpretation and its discriminative feature
   values. Check which reference value is closest to the query for
   each feature. Ties appear as neutral. Inspect the saved tuple
   label, model decision source and measured alignment. New numeric runs retain the validated model class. In historical records, the original numeric rule could override a proposed class.
4. **Feature contributions and evidence aggregation** show the saved
   feature attributions, their rationales and comparison numbers,
   weighted class support and the retrieved references. Select a
   comparison row with the mouse or keyboard to inspect it. A driver
   attribution describes the recorded interpretation. Experimental
   evidence is needed to establish a causal effect.
5. **Original structured prediction record** contains the input JSON
   with the original text. An additional explanation, when supplied
   to the renderer, is available in an expandable section. Fields
   missing from the saved record may be unavailable in the viewer.

### Export your own saved classification

Pass a single feature-table prediction record to
`molactagent.report.render_html_report`. Obtain it with
`result.to_dict()` from an estimator result or `outcome.raw_result`
from a pipeline `SampleOutcome`. Add `report_context` to supply
presentation details. The renderer reads that dictionary to enable
the named-compound viewer. Replace the example indices, names and values
below with those of your run.

```python
from copy import deepcopy
import json
from pathlib import Path

from molactagent.report import render_html_report

record = json.loads(Path("prediction.json").read_text(encoding="utf-8"))
display_record = deepcopy(record)
display_record["report_context"] = {
    "sample_name": "My compound",
    "reference_names": {"0": "Phenol", "1": "Anisole"},
    "reference_feature_values": {
        "0": {"MolWt": 94.113, "NumHDonors": 1},
        "1": {"MolWt": 108.140, "NumHDonors": 0},
    },
    "feature_labels": {
        "MolWt": "Molecular mass (Da)",
        "NumHDonors": "Hydrogen-bond donors",
    },
    "feature_descriptions": {
        "MolWt": "Average molecular mass in daltons.",
        "NumHDonors": "Number of hydrogen-bond donor groups.",
    },
    "display_features": ["MolWt", "NumHDonors"],
    "input_description": "Describe the representation and assay context used.",
}

html = render_html_report(display_record, title="My compound — MolActAgent")
Path("compound_report.html").write_text(html, encoding="utf-8")
```

| `report_context` key | What to supply |
| --- | --- |
| `sample_name` | Display name of the query. |
| `reference_names` | Reference index to display name. Use string keys in JSON. |
| `reference_feature_values` | Reference index to feature-value mapping in the same units and representation as `test_feature_values`. |
| `feature_labels`, `feature_descriptions` | Readable names, definitions and units. The feature codes stay visible. |
| `display_features` | Features to show first. The viewer also shows the other discriminative features. |
| `initial_ref_indices` | Optional class-to-reference-index mapping to choose the initial comparison. |
| `input_description`, `footer` | Optional run description and provenance. |

Use the indices found in `tuple_results[*].ref_indices` to map the
reference values and names. Missing reference values appear as
unavailable. Keep the original JSON alongside the HTML.

### Batch and per-sample outputs

`molactagent run --output-dir` can generate a batch summary and aggregate
interpretability reports from the saved comparisons. Add `--per-sample`
for individual HTML, Markdown and JSON reports. The CLI can request an
additional model-written narrative for HTML or Markdown. Use
`--per-sample --per-sample-format json` for the structured records alone.
Rendering a saved record with `render_html_report` uses the supplied data
and optional explanation. The function also accepts `class_labels` and `title`.

The CLI uses the standard feature-table layout. Supply `report_context` to
`render_html_report` to include additional context in your own export.

[Per-sample tutorial](tutorial.md#adding-per-sample-reports) · [Renderer source](../molactagent/report.py)
