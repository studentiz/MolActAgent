# How MolActAgent supports assay decisions

MolActAgent helps researchers decide which compounds to test next when they already have results from a biological activity test, often called an assay. It compares each candidate with compounds measured in that same test and shows the evidence behind its active or inactive assessment. A reference compound is one already measured; a candidate is one whose result is not yet known.

## Molecular classification

The molecular classifier compares candidate structures with compounds already measured under comparable conditions. A label such as active has meaning within the study's endpoint, protocol and cutoff. Use the same definition for all reference compounds in the run.

### Prepare the evidence

Supply candidate structures, structures and activity labels for the measured compounds, and the definition of activity in your assay. MolActAgent checks that both active and inactive comparisons remain after excluding any reference with the same specified structure as the candidate. An inconclusive report can flag a gap in those comparisons.

SMILES is a compact text representation of a compound’s structure. Stereochemistry describes the three-dimensional arrangement of atoms; include it when known because two structures with the same atoms and bonds can behave differently. MolActAgent uses a computer-readable summary of atom and bond patterns (a structural fingerprint) to find related compounds in each measured group. Similarity means the structures resemble one another; it does not by itself establish the biological result.

[Prepare your assay data](tutorial.md#use-your-own-data) · [Supported input fields](tutorial-reference.md#molecular-cli)

### From comparisons to a recommendation

A language model, an AI system trained to work with text, compares the candidate with selected active and inactive compounds and explains which structural differences support its judgment. MolActAgent checks the returned classes and combines usable judgments. Where the required evidence exists, additional comparisons can assess a local halogen change or stereochemistry before the final prediction is recorded. The report presents the decision, disagreements and details of the comparisons. If the evidence or responses leave the class unresolved, the report marks it inconclusive.

A conventional machine-learning classifier learns patterns from labeled compounds and applies them to a new one. MolActAgent instead retrieves measured comparisons for each specific candidate and asks a pre-trained AI language model to assess those comparisons for the stated test. A researcher can then check the cited structures and measured activity. The result supports experimental prioritization. Confidence in the prediction depends on the quality and coverage of the measured reference compounds.

[Read the report](reports.md#reports-from-smiles) · [Default settings](tutorial-reference.md#default-molecular-settings)

### Review when local activity support is missing

In the worked bioactivity example, an additional AI judgment is included when active compounds have broad local support in that test but the candidate lacks a direct active comparison at a key structural site. This support check selects cases for review; it does not choose the final activity class. The AI model assesses the same-test chemical evidence and returns the final decision.

The [compound bioactivity walkthrough](../examples/bioactivity-tutorial/compound_bioactivity_tutorial.ipynb) follows a candidate through this process and explains its measured comparisons and final classification. Results from the included biological tests do not establish performance on a different endpoint or protocol.

### Pairwise reference comparisons

The optional pairwise method shows the model one measured active compound and one measured inactive compound at a time. The report keeps the separate judgments and identifies which pairs were used. This method is useful when a comparison between individual compounds is the form of evidence the researcher wants to inspect.

[Run pairwise comparisons](tutorial.md#pairwise-reference-profile)

## Feature-table engine

The numeric classifier makes classification judgments from precomputed features. It compares nearby rows using the same feature definitions and units, small sets of reference rows, and the values the model supplies in support of its judgment. It combines usable judgments and keeps the evidence available to inspect.

[Numeric inputs](tutorial-reference.md#numeric-table-inputs) · [How individual comparisons work](feature-table-design.md#tuple-construction-and-assessment) · [How decisions are combined](feature-table-design.md#aggregation-and-result-fields)

## Replay molecular decisions

Recording a run preserves the effective settings, software versions, input fingerprints, and model replies or errors. Offline replay rebuilds requests and verifies them against the recording. Keep the original input files and use matching chemistry dependencies. Replay tests whether the saved replies give the same decisions. A fresh run sends new requests to the model service.

[Replay instructions](tutorial.md#replay-a-recorded-run) · [Run settings and report](reports.md#reports-from-smiles)

## Limits of the evidence

A chemically distant reference, an unmeasured structural change or incompletely specified stereochemistry can weaken a comparison. Repeated model judgments on shared evidence can be correlated. Read the measured results, the rationale and any plausible opposing interpretation when choosing candidates. An assay result under the stated conditions is the way to confirm a prediction.
