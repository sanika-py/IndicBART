# Dataset attribution and evaluation

Eight versioned CSV files contain 23,440 rows in total. Counts include reused examples. The CSV files are distinct experiment inputs, so do not merge them into one training set. See [catalog.csv](catalog.csv) for row counts and SHA-256 checksums.

| Folder | Versions | Use |
|---|---|---|
| base | V5 | Initial training corpus |
| corrective | V5.1 | Corrective examples for the selected model |
| experimental | V5.2 and V5.3 | Research only. Neither checkpoint was accepted |
| legacy | V1 through V4 | Historical experiments |

Wikipedia-derived examples are adapted from English, Hindi and Marathi Wikipedia contributors via the Wikimedia Wikipedia dataset. Their source links, attribution and license fields are retained in the respective CSVs. The texts were selected, edited and paired with simplifications. The Wikipedia adaptations, including corresponding excerpts in the research files, are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Follow the article links for contributor histories. Rows labeled original_synthetic were generated for these experiments. That label is a provenance marker and does not confer any additional license.

Treat automated targets as draft references. Check facts, negation, dates and quantities before reuse. Evaluation outputs and review examples must stay out of training. The checkpoint export supplies its own splits in the private build.
