# AGENTS.md

## Mission
Maintain a reproducible research codebase for proactive network operations with three sequential modules:

1. Predictive Lifetime Modeling
2. Structured LLM-Guided Anomaly Detection + Coarse-Grained RCA
3. Risk-Aware Recovery

## Engineering Contract

- Keep pipeline config-driven (`configs/default.yaml` as source of truth).
- Preserve symbol consistency with paper notation (`Rhat_d`, `Delta_d`, `S_d`, `Pi_d`, `J_d`).
- Never fabricate data, labels, or metrics.
- Keep audited benchmark and proxy benchmark strictly separated.
- Prefer small, testable functions in `src/`; avoid embedding core logic only in notebooks.

## Runtime Contract

- Primary raw input: `traceroute_logs/*.jsonl`
- Primary processed artifacts: `data/processed/*.parquet`
- Final outputs: `results/predictions`, `results/tables`, `results/figures`, `results/cases`, `results/reports`

## Module Boundaries

- `src/data`: ingestion, ip->asn, path cleaning, route instances, topology snapshots, benchmark builders
- `src/graph`: GraphSAGE-style encoder
- `src/temporal`: temporal RTT encoder (transformer + lite fallback)
- `src/lifetime`: feature fusion + RF training/inference
- `src/anomaly`: anomaly score and evidence schema
- `src/rca`: rule-based ranking and deterministic baselines
- `src/llm`: constrained reasoning clients (mock/openai)
- `src/recovery`: repository + risk-aware planner + baselines
- `src/evaluation`: RQ metrics and evaluators

## Required Scripts

- Data: `build_dataset.py`, `build_route_instances.py`, `build_audited_benchmark.py`
- Train/Infer: `train_lifetime_model.py`, `run_lifetime_inference.py`
- Detection/RCA/Recovery: `run_anomaly_detection.py`, `run_rca.py`, `run_recovery.py`
- Evaluation: `eval_rq1.py`, `eval_rq2.py`, `eval_rq3.py`, `eval_rq4.py`, `grid_search_windows.py`
- Paper export: `export_tables_for_paper.py`, `plot_ecdf.py`, `plot_sensitivity.py`, `plot_case_studies.py`

## Quality Gates Before Merge

1. `python3 -m pytest -q` passes.
2. Main pipeline runs end-to-end with current config.
3. `results/tables/*.csv` and `.tex` are regenerated.
4. `results/figures/*.png` and `.pdf` are regenerated.
5. README and docs remain consistent with current scripts and paths.

## Known Practical Defaults

- RCA default uses `mock` mode for offline reproducibility.
- Recovery caps events (`recovery.max_events`) to control runtime.
- Grid search script supports bounded observations for tractable sensitivity runs.
