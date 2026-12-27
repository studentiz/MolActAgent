<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/molactagent-dark.svg">
    <img src="docs/assets/molactagent.svg" width="368" alt="MolActAgent">
  </picture>
</p>

<p align="center"><strong>Molecular bioactivity assessment from limited experimental data</strong></p>

<p align="center"><a href="https://studentiz.github.io/MolActAgent/">Project site</a> · <a href="docs/design.md">Method</a> · <a href="docs/tutorial.md">Tutorial</a> · <a href="https://studentiz.github.io/MolActAgent/cell-assay.html">Example report</a> · <a href="examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb">Notebook</a> · <a href="examples/bioactivity-tutorial/reproduction/README.md">Data and reproducibility</a></p>

MolActAgent is an AI agent that helps chemists prioritize compounds for testing when experimental data are scarce.

A candidate may closely resemble both active and inactive compounds in the same assay. Which structural differences help explain the observed variation in activity, and what do they suggest about the candidate?

The chemist supplies the candidate structure, the criteria for activity, and the structures and activity labels of compounds already tested. MolActAgent retrieves similar compounds from each group. **An AI language model evaluates the structural differences in light of the assay results and predicts whether the candidate will meet the activity criterion.** The report identifies the analogs that support the prediction and those that cast doubt on it.

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/assets/readme/assessment-mobile-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/assets/readme/assessment-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/assessment-dark.svg">
  <img src="docs/assets/readme/assessment.svg" width="100%" alt="Figure 1. How MolActAgent assesses activity. In this schematic, the AI compares a candidate with active and inactive analogs from the same assay. The chemist inspects the evidence for and against the prediction before choosing what to test.">
</picture>

## Scientific rationale

In medicinal chemistry and natural products research, compounds often become available for testing in small batches. Decisions about the next round of synthesis, isolation, or testing may depend on just a few active compounds. Reserving enough compounds to evaluate a predictive model can leave too few active compounds to train it.

Chemists can often recognize informative structure–activity relationships even in a small series. A scaffold shared by active and inactive compounds offers little basis for distinguishing them. A chemist might instead examine pairs of analogs that differ at a single position. Does the same substitution consistently accompany a change in activity across the series?

For each new candidate, the chemist must find relevant analogs, check the assay records, and look for exceptions to a proposed explanation. MolActAgent automates this search across a batch of candidates. Cheminformatics tools identify and compare structures. A pretrained language model interprets the comparisons in the context of the assay, so researchers can use their measurements directly without training a separate model for each assay.

## How the AI assesses structure–activity relationships

### Choosing reference compounds

Whether a compound is classified as active depends on the assay endpoint, the experimental conditions, and the criteria used to interpret the measurements. Here, *inactive* means that the compound did not meet the specified criterion for activity in that assay.

Compounds tested under comparable conditions in the same assay serve as **reference compounds**. MolActAgent searches the active and inactive groups separately for analogs of each candidate. This gives the model evidence from both groups even when one is much smaller than the other.

### Interpreting structural differences

Two close analogs can differ substantially in activity. The AI compares the scaffold, substitution pattern, and stereochemistry of the candidate with those of each reference. It considers whether the experimental comparisons help isolate the effect of a particular change, identifies the compounds that support its prediction, and describes the strongest evidence for the alternative interpretation.

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/assets/readme/contrast-mobile-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/assets/readme/contrast-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/contrast-dark.svg">
  <img src="docs/assets/readme/contrast.svg" width="100%" alt="Figure 2. Interpreting a change in activity. Two independent pairs of hypothetical analogs differ in activity. Only one substituent changes in the first pair. In the second, changes at two sites make their effects difficult to separate.">
</picture>

Figure 2 illustrates two independent comparisons. In the first pair, the difference in activity is associated with a single substitution. In the second pair, two substituents change together. If the model attributes the difference in activity to one of them, a chemist can check whether other analogs in the report support that interpretation. The proposed relationship remains a hypothesis for experimental testing.

### Reviewing disagreements

The model can interpret the same observations differently across repeated assessments. MolActAgent combines the judgments and retains the compounds and reasons cited in each. When the available analogs permit a more focused comparison, the software can ask the model to reassess a specific feature, such as stereochemistry. The report shows whether this review changed the prediction.

An **inconclusive** result means that MolActAgent could not assign an activity class. This can happen if only one reference class remains after excluding structures identical to the candidate, or if too few model responses yield a usable prediction. A prediction of **inactive** means the candidate is expected to fall short of the assay criterion.

[Method and design choices](docs/design.md) · [Comparing one active and one inactive reference at a time](docs/tutorial.md#use-the-pairwise-reference-profile)

## Using the report to plan the next experiment

The [interactive report](https://studentiz.github.io/MolActAgent/cell-assay.html) groups candidates by predicted activity. Select a compound to examine the evidence behind its prediction.

| Source | What to look for |
| --- | --- |
| Experimental records | The activity class of each reference compound, together with the original measurement and source when supplied. |
| Chemical calculations | Structures shown side by side, measures of structural similarity, and molecular properties calculated from the structures. |
| AI assessment | The predicted class, the analogs cited in support, counterexamples, and any disagreements between assessments. |

**To find active compounds**, start with candidates predicted to be active and inspect their closest inactive analogs. If the same reasoning would also predict activity for those inactive compounds, the proposed explanation deserves closer scrutiny.

**To investigate a structure–activity relationship**, look for disagreements. When two explanations fit the existing data, a compound for which they predict different outcomes can help distinguish between them.

MolActAgent predicts an activity class under the specified conditions. Potency still requires experimental measurement. Several model judgments may draw on the same observations, and the model score is not a calibrated probability of activity.

[Guide to reading an evidence report](docs/reports.md#reports-from-smiles)

## Assessing activity from a table of molecular properties

If molecular properties are already available, MolActAgent can use them directly. Each row represents a compound and each column represents a property, such as molecular weight, polar surface area, or the number of hydrogen bond donors. Include the activity class for each reference compound. Use the same property names and units in a separate table of candidates.

A candidate may be closer to an active reference in molecular weight but closer to an inactive reference in polar surface area. Which property is more informative for this assay?

For each comparison, the software selects one reference from each class and provides the activity labels of other compounds with similar properties. **The AI uses the assay description and the meaning of each property to explain which differences carry the most weight.** It cites specific values that support its judgment and identifies evidence that points in the opposite direction.

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/assets/readme/properties-mobile-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/assets/readme/properties-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/properties-dark.svg">
  <img src="docs/assets/readme/properties.svg" width="100%" alt="Figure 3. When properties disagree. A hypothetical candidate is closer to the active reference in molecular weight and to the inactive reference in polar surface area. The model explains its assessment and the software checks the values it cites.">
</picture>

MolActAgent checks the values cited by the model against the input table and combines valid judgments across different sets of references. The report lets researchers check whether the model emphasizes the same properties and reaches the same conclusion as the references change. Numerical checks can detect a misquoted value. The chemical interpretation still requires review.

The same approach can distinguish among three or more classes. The [design notes for numerical data](docs/feature-table-design.md) describe how the software selects references, checks the cited values, and combines judgments.

## Evaluation and reproducibility

### Testing predictions against known outcomes

Before using MolActAgent to select new compounds, a chemist can ask how well it would have performed in a completed assay. If one compound had been left untested, could the AI have predicted its activity from the results for the others?

MolActAgent retains the compound's structure but withholds its measured activity. It uses the remaining compounds from the same assay as references and records a prediction before comparing it with the withheld result. Repeating this procedure once for each compound is called **leave-one-out evaluation**.

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="docs/assets/readme/validation-mobile-dark.svg">
  <source media="(max-width: 680px)" srcset="docs/assets/readme/validation-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/validation-dark.svg">
  <img src="docs/assets/readme/validation.svg" width="100%" alt="Figure 4. Leave-one-out evaluation. The model sees the candidate structure and the results for the other compounds in the assay. The measured outcome for the candidate is withheld until after the prediction has been recorded.">
</picture>

The repository includes **154 individual predictions across eight assays**, with performance reported separately for each assay. When active compounds are rare, classifying every compound as inactive can yield high overall accuracy while missing every active compound. For this reason, the results include the fraction of active compounds correctly identified and the corresponding fraction for inactive compounds. Their mean is the *balanced accuracy*.

These results describe performance within each assay. Predictive performance under different assay conditions or activity criteria requires separate evaluation.

### Reproducing the results from recorded AI responses

The [Jupyter notebook](examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb) follows a compound from the original measurements through reference selection and the AI assessment. It shows which comparisons the model cited and how the prediction compares with the measured outcome.

To reproduce the results in the repository, MolActAgent rebuilds the comparisons from the assay data. It checks each request against the original before using the recorded AI response to recalculate predictions and evaluation metrics. Once the software is installed, this process runs locally without an API key.

Running the model again on the same compounds may yield different predictions. A new run, whether on these compounds or on new candidates, requires access to a model service.

[Data sources and activity criteria](examples/bioactivity-tutorial/reproduction/docs/data.md) · [Reproduction instructions](examples/bioactivity-tutorial/reproduction/README.md) · [Individual predictions](examples/bioactivity-tutorial/reproduction/results/assay_assessment/molecule_predictions.csv) · [Assay-level results](examples/bioactivity-tutorial/reproduction/results/assay_assessment/task_metrics.csv)

## Documentation and tutorials

### Methods and rationale

| Document | Topics |
| --- | --- |
| [Molecular assessment](docs/design.md) | Why both active and inactive analogs matter, how chemical calculations inform AI judgments, and when a prediction merits further review. |
| [Classification from numerical data](docs/feature-table-design.md) | How nearby compounds inform reference selection and how the software checks the evidence cited by the model. |
| [Evaluation methods](examples/bioactivity-tutorial/reproduction/docs/method.md) | How to interpret the performance measures and what conclusions the experiments support. |

### Practical guides

| Resource | What you can do |
| --- | --- |
| [Tutorial](docs/tutorial.md) | Install MolActAgent, prepare assay data, configure the model, and run an assessment. |
| [Bioactivity notebook](examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb) | Trace a prediction for one compound and reproduce the results for all eight assays. |
| [Report guide](docs/reports.md) | Compare structures, examine conflicting evidence, and follow changes in a prediction after review. |
| [Command-line and Python reference](docs/tutorial-reference.md) | Check input formats, model settings, batch processing options, and Python interfaces. |

## Run MolActAgent on your assay

You can [explore a complete report](https://studentiz.github.io/MolActAgent/cell-assay.html) in a browser without installing the software. To assess your own candidates from molecular structures, follow the steps below.

### Prepare the input files

Prepare two CSV files and a short description of the assay. Use a unique identifier for each compound. Record each structure as a SMILES string, a single line of text that encodes a molecular structure. Include stereochemistry when known.

| File | Contents |
| --- | --- |
| `reference.csv` | Measured compounds with columns `id,smiles,label`. Include both `active` and `inactive` compounds. |
| `query.csv` | Candidate compounds with columns `id,smiles`. Keep any known outcomes separate for later comparison. |
| `assay.txt` | The biological system or target, assay conditions, endpoint, units, and criteria for activity. Specify both cutoffs if separate criteria define the active and inactive groups. |

You can include measurements and source links in the reference table for inspection in the report. To make quantitative activity data available to the AI during prediction, see the [molecular input options](docs/tutorial-reference.md#molecular-cli). For precomputed molecular properties, see [numerical input tables](docs/tutorial-reference.md#numeric-table-inputs).

### Installation

MolActAgent supports Python 3.10–3.12. The commands below assume that Git and Python 3.12 are installed on macOS or Linux. Run them in a terminal.

```bash
git clone https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

### Configuration

Place the three input files in the `MolActAgent` directory. From that directory, create a local configuration file.

```bash
molactagent init-config --path llm_config.jsonc
```

Enter the service URL, model name, and API key in `llm_config.jsonc`. MolActAgent supports local and remote services compatible with the OpenAI Chat Completions API. It sends the assay description and selected structural comparisons to the configured service. Before analyzing unpublished compounds, check that you can share these data with the selected service.

### Run the assessment

```bash
molactagent molecular \
  --reference reference.csv --test query.csv \
  --id-column id --endpoint @assay.txt \
  --llm-config llm_config.jsonc \
  --record assay-responses.json --output-dir assay-output
```

Open `assay-output/report.html` in a browser to inspect the predictions and supporting evidence. The software also saves the results in `assay-output/predictions.json`. To replay this assessment later, retain the input files, `assay-responses.json`, and a record of the software versions used.

[Offline demonstration](docs/tutorial.md#replay-a-complete-prediction) · [Model configuration](docs/tutorial-reference.md#model-and-api-configuration) · [Python interfaces](docs/tutorial-reference.md#python-interfaces) · [Replay a recorded assessment](docs/tutorial.md#replay-a-recorded-run)

## Citation and license

Please cite the version of MolActAgent used in your research.

> MolActAgent contributors (2026). *[MolActAgent](https://github.com/studentiz/MolActAgent)* (version 0.11.4). Research software.

The software and original project materials are licensed under [MITNC-1.0](LICENSE). Section 2 sets out the exclusions and the rights of independent users. Third-party [data](data/SOURCES.md) and [fonts](docs/assets/fonts) retain their respective licenses.

[Citation metadata](CITATION.cff) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Report an issue](https://github.com/studentiz/MolActAgent/issues)
