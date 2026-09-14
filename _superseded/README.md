# Superseded scripts

These scripts produced the numbers in **earlier drafts** of SNCS-D-26-00878.
They are retained for provenance only and are **no longer used**.

## Why they were retired

The manuscript's tables were drawn from six different scripts running on **three
different analysis populations** with **six different LightGBM configurations**,
in **two different Python/scikit-learn environments**. Rows from different runs
were combined within single tables. This made the reported figures internally
consistent with each other but not reproducible from any single execution.

| Script | Produced | Population | LightGBM |
|---|---|---|---|
| `reproduce_results.py` | cluster-validation table, leaky-model table | observed floor area (~45,700) | 200 / 31 / 0.10 |
| `results_section_recompute.py` | baseline, model-performance, per-cluster, segmentation, significance | dated, area imputed (52,716) | 500 / 63 / 0.04 |
| `revision_pipeline.py` | CV stability, tau sensitivity, segmentation alternatives, MLP | dated, area imputed (52,716) | 400–800 / 63 / 0.03 |
| `_protocol_cmp.py`, `_cvtab.py` | protocol-comparison table (0.836 / 0.850 / 0.817) | dated ∩ observed area (41,312) | 600 / 63 / 0.03 |
| `enrichment_recompute.py` | enrichment coverage and subset performance | dated, area imputed, split | 300 / 63 / 0.05 |
| `improve_model.py` | *(no number in the manuscript)* | observed area (45,702) | 800 / 63 / 0.03 |

The `verify_*.py` scripts compared recomputed values against **hard-coded
constants** that had drifted from the manuscript, so running them printed
"paper: X" lines that did not match the paper.

## Replacement

Everything above is now produced by a single script in the parent directory:

```
sncs_pipeline.py        one script, one environment, one number per quantity
make_tables.py          formats manifest.json into tables and a manuscript diff
tiebreak_sensitivity.py quantifies sensitivity to same-day record ordering
```

`sncs_pipeline.py` also fixes four defects present in the scripts here:

1. target encoding is **past-only** (expanding), not `KFold(shuffle=True)`;
2. rolling-origin CV refits the encoding **inside each fold**;
3. segment models use the **same configuration** as the global model;
4. missing-value imputation uses **training-set** medians for both train and test.

It adds an algebraic-composition leakage rule (Step 2b) that flags
`psf` by rule rather than by a hard-coded assertion, and reports ΔR² with
**paired** bootstrap intervals.
