<p align="center"><img src="docs/assets/logo.svg" alt="MolActAgent" width="76" height="76"></p>

# MolActAgent

**MolActAgent helps chemists decide which compounds to test next when only a few biological activity measurements are available. A biological activity test (often called an assay) measures how a compound behaves in a biological system. MolActAgent uses results from one test to compare candidate structures and returns an active or inactive assessment with the measured comparisons shown, so chemists can review the evidence before planning the next experiment.**

[![Version](https://img.shields.io/badge/version-0.11.4-20553d)](CHANGELOG.md#0114--2026-12-25)
[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-37483f)](LICENSE)
[![Tests](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/studentiz/MolActAgent/actions/workflows/tests.yml)

[Project site](https://studentiz.github.io/MolActAgent/) · [Start with your assay](#run-molactagent-on-your-assay) · [Tutorial](docs/tutorial.md) · [Design rationale](docs/design.md) · [Worked bioactivity example](examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb)

## 🧪 The problem MolActAgent helps with

Bioactivity experiments take time, samples and specialist equipment. Early in a study, researchers may have results for only a small number of compounds. They still need to choose which candidates deserve scarce samples and laboratory time.

MolActAgent turns those early measurements into a **shortlist with traceable reasons**. For each candidate, the report identifies measured compounds that support or challenge the prediction, so a chemist can review the evidence before planning the next experiment.

## 🔎 How a decision is made

```mermaid
flowchart LR
    A[Measure compounds in a biological test] --> B[Record which met that test's activity rule]
    B --> C[Add structures of compounds to consider]
    C --> D[Find similar compounds measured in the same test]
    D --> E[AI weighs the structural comparisons in the test's context]
    E --> F[MolActAgent gives a classification and shows the comparisons]
    F --> G[Chemist uses the evidence to prioritize the next experiment]
```

An AI model assesses the chemical comparisons in the context of the biological test. MolActAgent shows the measured compounds behind the assessment so a chemist can inspect the reasons. Chemical calculations help find and describe comparisons; they do not choose the final class. If the evidence or AI answers are insufficient, the result can be inconclusive.

## ⚗️ Run MolActAgent on your assay

A reference compound is one that has already been measured; a candidate is one whose result is not yet known. SMILES is a compact text form of a chemical structure. The test description states what was measured and how results are labeled active or inactive.

You need:

- measured active and inactive compounds from the same biological test and comparable conditions;
- candidate structures, usually as SMILES;
- an online AI service supported by MolActAgent, plus its service address, model name and private access key.

Install the package and chemistry dependencies:

```bash
git clone https://github.com/studentiz/MolActAgent.git
cd MolActAgent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]" -c examples/molecular/constraints.txt
molactagent --version
```

Prepare `reference.csv` with id, smiles and label columns, `query.csv` with candidate IDs and structures, and `assay.txt` with the target, what was measured, test conditions, units and the rule for labeling results. Configure an AI service supported by MolActAgent; its provider gives you the service address, model name and private access key. Create the settings file:

```bash
molactagent init-config --path llm_config.jsonc
```

Enter the service address, model name and private access key supplied by your provider in `llm_config.jsonc`. Then run:

```bash
molactagent molecular \
  --reference reference.csv --test query.csv \
  --id-column id --endpoint @assay.txt \
  --llm-config llm_config.jsonc \
  --record assay-responses.json --output-dir assay-output
```

Open `assay-output/report.html` in a browser. For each prediction, read the supporting and opposing evidence, compare measured references with your candidate, and inspect the judgments that led to the final class. Keep your input files and response recording so you can replay the same assessment later. New predictions require access to the configured AI service. [Open a complete example report](https://studentiz.github.io/MolActAgent/cell-assay.html).

## 📓 Follow a compound from experiment to assessment

The Jupyter walkthrough starts with compounds measured in biological tests. It follows one candidate through comparisons with measured compounds from the same test, shows the resulting activity classification and explains the evidence in plain language. A later section gives the complete results for every included experiment.

The notebook rebuilds the candidate comparisons, checks each saved AI answer against the request it belongs to, and recalculates the predictions and scores. This replay does not contact an online AI service. To assess new compounds, connect an AI service and request fresh judgments. [Open the compound bioactivity walkthrough](examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb) · [Read about the source experiments](examples/bioactivity-tutorial/reproduction/docs/data.md)

The included results describe only the listed experiments. They do not establish performance under a different biological test or protocol.

## 📚 Documentation

- [Project site](https://studentiz.github.io/MolActAgent/) explains the scientific problem and the role of MolActAgent.
- [Tutorial](docs/tutorial.md) walks through assay inputs, live use and reports.
- [Design rationale](docs/design.md) explains reference retrieval, AI judgments and how evidence is combined.
- [Report guide](docs/reports.md) explains molecular and numeric outputs.
- [Worked bioactivity example](examples/bioactivity-tutorial/README.md) explains the data, recorded AI replies, complete results and how to request new judgments.
- [Changelog](CHANGELOG.md) lists user-visible changes by software release.

## 📄 License and citation

The software and original project materials are available under [MITNC-1.0](LICENSE). Section 2 explains the exclusions and the rights of independent users. Third-party [data](data/SOURCES.md) and [fonts](docs/assets/fonts) retain their own terms. See [citation information](CITATION.cff).
