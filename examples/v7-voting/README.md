# Offline example for split molecular judgments

This example exercises the default policy in v0.9.1
(`unified_v7_final_r5_noextra_two_votes`). It uses molecule structures,
synthetic activity labels and scripted model replies.

1-Butanol (`Q1`) has two active and three inactive judgments and is
shortlisted. Diethyl ether (`Q2`) has one active and four inactive judgments
and is classified as inactive in this example. Neither candidate qualifies
for a follow-up comparison. The replay runs offline using the saved replies.
[Open the sample report](https://studentiz.github.io/MolActAgent/v7-voting-report.html) ·
[Replay instructions](../../docs/tutorial.md#replay-a-complete-prediction) ·
[Default policy](../../docs/design.md#default-v7-profile)
