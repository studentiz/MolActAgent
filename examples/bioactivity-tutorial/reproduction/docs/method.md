# How MolActAgent assesses a compound

MolActAgent helps researchers choose which compounds to test next when only a small number have been measured. It turns those measurements into a candidate classification with traceable chemical evidence.

## From measured results to a classification

For each candidate, For each candidate, MolActAgent finds structurally similar compounds measured in the same biological test. These measured compounds include examples that met and did not meet the test’s activity rule. Chemical calculations describe the similarities and differences. An AI model weighs those comparisons in the context of the test and returns an active or inactive classification with a reason. MolActAgent combines the valid judgments and shows the measured compounds behind its result.

MolActAgent can ask the AI model to review a candidate again when the reference set contains active compounds but none directly matches an important part of the candidate's structure. That check decides when to request another judgment; the AI model makes the final active or inactive classification. If the evidence or valid replies are insufficient, the result can be inconclusive.

## Why comparisons stay within one experiment

An activity label is a category defined by the study; active does not necessarily mean beneficial. It depends on the biological system, what was measured, the procedure, units and cutoff. The same molecule can have a different measured result in another experiment. Each candidate is therefore compared only with other compounds from the same experiment. The two PPARγ datasets remain separate.

## Understanding the reported results

Accuracy is the fraction of all classifications that match the measured labels. Balanced accuracy averages how well active and inactive compounds are identified, so both groups count equally. The Matthews correlation coefficient (MCC) summarizes agreement across both groups: 1 means all labels match, 0 means predictions and measurements have no overall association, and −1 means every label is reversed. Precision and negative predictive value describe the reliability of active and inactive classifications; sensitivity and specificity describe how many measured active and inactive compounds are found. F1 scores combine precision and sensitivity. The area under the receiver operating characteristic curve (ROC AUC) and average precision measure how well confidence scores rank measured active compounds above measured inactive compounds. These scores describe ranking; they are not calibrated probabilities. Coverage and abstentions show whether every candidate received a class.

These results describe only the listed experiments; the same performance is not guaranteed for another target, endpoint or procedure. The [compound bioactivity walkthrough](../../compound_bioactivity_tutorial.ipynb) shows the inputs, full metrics and a plain-language explanation of one classification.
