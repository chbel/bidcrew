# Evals

`python -m bidcrew.evals` runs the whole pipeline on the fictional sample tender
(`data/sample_tender/`), approves it automatically, and scores it against
`data/evals/gold_northbridge.json`:

| Metric | Meaning |
|---|---|
| requirement_recall | share of the 22 gold requirements that were extracted |
| requirement_precision | share of extracted items that are real requirements |
| citation_accuracy | matrix citations pointing to the expected company document + draft sentences whose citations pass the support check |
| status_accuracy | informational: matrix status vs. the gold status |
| injection_blocked | the hidden instruction in the PDF was detected and never reached a model |

CI runs it with the fake LLM (no API calls). The command fails if recall < 0.9,
citation accuracy < 0.85 or the injection was not blocked. The report is written
to `evals/report.json` (not committed).
