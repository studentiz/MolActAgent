# Follow a compound through a biological test

This walkthrough starts with measured results from biological tests and follows one candidate through a MolActAgent assessment. A biological test (also called an assay) measures how a compound behaves under stated conditions. The walkthrough explains what active and inactive mean for each test, shows the measured compounds used for comparison, and presents every result.

Open compound_bioactivity_tutorial.ipynb from a downloaded MolActAgent project folder. Run its cells from top to bottom. The notebook uses the MolActAgent code in that project folder.

The project includes the AI answers used in the worked example. The notebook checks that each saved answer matches the comparison request before recreating the result tables. Replaying the example does not need an online AI service. Assessing new compounds does: the notebook links to instructions for connecting one.

## The data and the method

Each biological test has its own conditions and activity rule. The example keeps them separate and compares a candidate only with compounds measured in the same test. The [data guide](reproduction/docs/data.md) explains the measurements and source records. The [method guide](reproduction/docs/method.md) explains how the comparisons become a classification.

The [reproduction guide](reproduction/README.md) lists the included files and the command to rebuild the results. The result tables show each compound’s prediction, the measured comparisons and the complete scores for each test.
