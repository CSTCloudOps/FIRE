# Experiment Protocol

## RQ1: Lifetime Prediction

Metrics:

- Avg.RE
- RE@0.2
- RE@0.5
- RE@1.0

Outputs:

- `results/tables/rq1_main.csv`
- `results/predictions/rq1_ecdf.parquet`
- `results/tables/rq1_window_sensitivity.csv`
- `results/predictions/lifetime_feature_importance.csv`

## RQ2: Anomaly Detection

Metrics:

- Precision
- Recall
- F1

Outputs:

- `results/tables/rq2_main.csv`
- `results/tables/rq2_theta_sensitivity.csv`
- `results/cases/rq2_case_studies.json`

## RQ3: RCA

Metrics:

- Hit@1
- Hit@3
- MRR

Outputs:

- `results/tables/rq3_main.csv`
- `results/tables/rq3_grouped.csv`
- `results/reports/rq3_error_analysis.json`

## RQ4: Recovery

Metrics:

- Success@1
- AvoidRate
- RelScore

Outputs:

- `results/tables/rq4_main.csv`
- `results/tables/rq4_hard_vs_soft.csv`

## Reporting Rules

- Report whether each result uses audited benchmark or proxy benchmark.
- Keep proxy-based conclusions marked as proxy.
- Export paper tables as booktabs LaTeX with metadata via:

```bash
python3 scripts/export_tables_for_paper.py --config configs/default.yaml
```
