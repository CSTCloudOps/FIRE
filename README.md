# FIRE: From Firefighting to Fire Prevention in Wide-Area Cyber Operations

This repository contains the reproducible research pipeline for **FIRE**, a
proactive wide-area network operations framework built from traceroute
measurements.

FIRE reframes routing anomaly handling from reactive firefighting to proactive
fire prevention. Instead of flagging every route change or relying on scarce
anomaly labels, the system first predicts how long the current route should
remain stable. Unexpectedly early route changes are then treated as operational
signals for structured anomaly reasoning, coarse-grained root cause localization,
and risk-aware recovery recommendation.

The implementation is organized around the three sequential modules described in
the FIRE paper:

1. **Predictive Lifetime Modeling**
2. **Structured LLM-Guided Anomaly Detection and Coarse-Grained RCA**
3. **Risk-Aware Recovery**

`configs/default.yaml` is the source of truth for paths, model settings,
thresholds, benchmark settings, and recovery weights.

## Paper-To-Code Map

| FIRE paper concept | Symbol | Implementation |
| --- | --- | --- |
| ASN path observation | `p_d(t)` | `data/processed/observations.parquet` |
| Route instance | `I_d_i` | `src/data/route_instances.py` |
| Route lifetime | `L_d_i` | `data/processed/route_instances.parquet` |
| Route age | `A_d(t)` | `observations_enriched.parquet` |
| True remaining lifetime | `R_d(t)` | `lifetime_features.parquet` |
| Predicted remaining lifetime | `Rhat_d(t)` | `results/predictions/lifetime_predictions.parquet` |
| Observed time to next change | `Delta_d(t)` | `src/data/route_instances.py` |
| Early-change anomaly score | `S_d(t)` | `src/anomaly/scoring.py` |
| Suspicious-entity ranking | `Pi_d(t)` | `src/rca/` and `src/llm/` |
| Recovery objective | `J_d(q,t)` | `src/recovery/planner.py` |

## System Overview

### 1. Predictive Lifetime Modeling

This module estimates `Rhat_d(t)`, the predicted remaining lifetime of the
current route for destination `d`.

Main steps:

- parse raw traceroute logs into cleaned ASN-path observations
- segment observations into route instances
- build rolling topology snapshots `G(t)`
- learn GraphSAGE-style topology embeddings
- encode node-level RTT histories with a transformer encoder or lightweight
  fallback
- fuse topology, temporal, and statistical lifetime features
- train a Random Forest lifetime predictor

Key code:

- `scripts/build_dataset.py`
- `scripts/build_route_instances.py`
- `scripts/train_lifetime_model.py`
- `scripts/run_lifetime_inference.py`
- `src/data/`, `src/graph/`, `src/temporal/`, `src/lifetime/`

### 2. Structured LLM-Guided Anomaly Detection and RCA

FIRE defines an anomaly as an early-change inconsistency:

```text
S_d(t) = (Rhat_d(t) + epsilon) / (Delta_d(t) + epsilon)
```

If `S_d(t) >= theta`, the route change is passed to structured RCA. The system
does not ask an LLM to freely reason over raw logs. It first builds a constrained
evidence object containing lifetime inconsistency, new nodes, new links,
divergence-boundary entities, local RTT perturbations, and related context. The
RCA module then ranks suspicious nodes and links as `Pi_d(t)`.

The default RCA mode is `mock`, which keeps the pipeline fully offline and
reproducible. Online OpenAI reasoning can be enabled through
`configs/default.yaml` and `OPENAI_API_KEY`.

Key code:

- `scripts/run_anomaly_detection.py`
- `scripts/run_rca.py`
- `src/anomaly/`, `src/rca/`, `src/llm/`

### 3. Risk-Aware Recovery

Given a suspicious-entity ranking `Pi_d(t)`, FIRE retrieves candidate historical
paths and scores them with the risk-aware recovery objective:

```text
J_d(q,t) =
  lambda1 * RiskNode(q,t)
+ lambda2 * RiskLink(q,t)
+ lambda3 * Novelty(q,t)
- lambda4 * Reliability(q)
```

The selected recovery path minimizes `J_d(q,t)`. The implementation supports
both soft penalties and hard avoidance for suspicious entities.

Key code:

- `scripts/run_recovery.py`
- `src/recovery/`

## Repository Layout

```text
configs/                  Experiment and pipeline configuration
docs/                     System overview, data schema, experiment protocol
scripts/                  Reproducible command-line entry points
src/data/                 Ingestion, IP-to-ASN mapping, route instances, topology
src/graph/                GraphSAGE-style topology encoder
src/temporal/             RTT temporal encoder and lightweight fallback
src/lifetime/             Feature fusion and lifetime prediction
src/anomaly/              Anomaly scoring and structured evidence schema
src/rca/                  Deterministic RCA rules and baselines
src/llm/                  Mock and OpenAI constrained reasoning clients
src/recovery/             Path repository, planner, and recovery baselines
src/evaluation/           RQ metrics and evaluators
tests/                    Unit and smoke tests
traceroute_logs/          Primary raw traceroute input
data/processed/           Generated processed artifacts
results/                  Predictions, tables, figures, cases, reports
FIRE.pdf                  Paper draft used as the method reference
```

## Data And Artifacts

Primary raw input:

- `traceroute_logs/*.jsonl`

Primary processed artifacts:

- `data/processed/observations.parquet`
- `data/processed/observations_enriched.parquet`
- `data/processed/route_instances.parquet`
- `data/processed/topology_edges.parquet`
- `data/processed/node_features.parquet`
- `data/processed/node_signal.parquet`
- `data/processed/node_embeddings.parquet`
- `data/processed/lifetime_features.parquet`

Final outputs:

- `results/predictions/`
- `results/tables/`
- `results/figures/`
- `results/cases/`
- `results/reports/`

The FIRE paper discusses multiple evaluation settings. This repository is wired
to the local active-measurement traceroute logs by default. Any additional
dataset should be added through configuration and processed into the same
artifact schema.

## Environment

Python 3.9+ is recommended.

```bash
python3 -m pip install --user -r requirements.txt
```

Optional:

- `torch` can be installed to enable the transformer temporal encoder.
- Without `torch`, the temporal encoder uses the configured lightweight
  fallback.
- `OPENAI_API_KEY` is required only when `rca.llm_mode: openai`.

## End-To-End Reproduction

Run commands from the repository root.

```bash
# 1. Build cleaned ASN-path observations from traceroute logs.
python3 scripts/build_dataset.py --config configs/default.yaml

# 2. Build route instances, topology snapshots, node embeddings, and features.
python3 scripts/build_route_instances.py --config configs/default.yaml

# 3. Train the predictive lifetime model.
python3 scripts/train_lifetime_model.py --config configs/default.yaml

# 4. Optional offline inference with the saved lifetime model.
python3 scripts/run_lifetime_inference.py --config configs/default.yaml

# 5. Compute S_d and build structured anomaly evidence.
python3 scripts/run_anomaly_detection.py \
  --config configs/default.yaml \
  --pred-file results/predictions/lifetime_predictions.parquet

# 6. Run structured RCA. The default config uses offline mock LLM mode.
python3 scripts/run_rca.py --config configs/default.yaml --method Ours

# 7. Build audited-template and proxy benchmarks.
python3 scripts/build_audited_benchmark.py \
  --config configs/default.yaml \
  --anomaly-file results/predictions/anomaly_events.parquet \
  --rca-file results/predictions/rca_results.parquet

# 8. Run risk-aware recovery.
python3 scripts/run_recovery.py --config configs/default.yaml

# 9. Evaluate the four research questions.
python3 scripts/eval_rq1.py \
  --config configs/default.yaml \
  --pred-file results/predictions/lifetime_predictions.parquet

python3 scripts/eval_rq2.py \
  --config configs/default.yaml \
  --anomaly-file results/predictions/anomaly_events.parquet \
  --sweep-file results/predictions/anomaly_theta_sweep.parquet \
  --proxy-benchmark data/benchmarks/proxy/proxy_benchmark.jsonl

python3 scripts/eval_rq3.py \
  --config configs/default.yaml \
  --proxy-benchmark data/benchmarks/proxy/proxy_benchmark.jsonl

python3 scripts/eval_rq4.py --config configs/default.yaml

# 10. Regenerate sensitivity results, figures, and paper tables.
python3 scripts/grid_search_windows.py \
  --config configs/default.yaml \
  --grid-config configs/windows_grid.yaml \
  --max-combos 2 \
  --max-observations 30000

python3 scripts/plot_ecdf.py --config configs/default.yaml
python3 scripts/plot_sensitivity.py --config configs/default.yaml
python3 scripts/plot_case_studies.py \
  --config configs/default.yaml \
  --case-json results/cases/rq2_case_studies.json
python3 scripts/export_tables_for_paper.py --config configs/default.yaml
```

## Evaluation Protocol

The evaluation follows the FIRE paper pipeline and exports one group of artifacts
per research question.

| RQ | Goal | Metrics | Main outputs |
| --- | --- | --- | --- |
| RQ1 | Lifetime prediction | Avg.RE, RE@0.2, RE@0.5, RE@1.0 | `results/tables/rq1_main.csv`, `results/predictions/rq1_ecdf.parquet` |
| RQ2 | Early-change anomaly detection | Precision, Recall, F1 | `results/tables/rq2_main.csv`, `results/tables/rq2_theta_sensitivity.csv` |
| RQ3 | Coarse-grained RCA | Hit@1, Hit@3, MRR | `results/tables/rq3_main.csv`, `results/tables/rq3_grouped.csv` |
| RQ4 | Risk-aware recovery | Success@1, AvoidRate, RelScore | `results/tables/rq4_main.csv`, `results/tables/rq4_hard_vs_soft.csv` |

Paper-ready LaTeX tables are generated by:

```bash
python3 scripts/export_tables_for_paper.py --config configs/default.yaml
```

## Benchmark Policy

FIRE intentionally separates manually audited labels from proxy labels.

Audited benchmark:

- path: `data/benchmarks/audited/manual_template.jsonl`
- purpose: manual operations review
- labels are not fabricated by code

Proxy benchmark:

- path: `data/benchmarks/proxy/proxy_benchmark.jsonl`
- purpose: offline reproducibility when human labels are unavailable
- conclusions based on this benchmark must be reported as proxy results

Do not mix audited and proxy benchmarks in the same reported conclusion.

## Configuration Notes

Important defaults in `configs/default.yaml`:

- `paths.traceroute_logs_dir: traceroute_logs`
- `paths.processed_dir: data/processed`
- `paths.results_root: results`
- `dataset.required_first_hop_asn: AS7497`
- `dataset.asn_prefix_overrides`: optional CIDR-to-ASN correction map
- `dataset.train_split_ratio` and `dataset.val_split_ratio`: chronological
  split ratios
- `anomaly.theta`: threshold for `S_d`
- `rca.llm_mode: mock`: offline reproducible RCA
- `recovery.mode: soft`
- `recovery.max_events`: runtime cap for recovery evaluation
- `recovery.lambda1` to `recovery.lambda4`: weights in `J_d(q,t)`

To disable the first-hop ASN filter, set `dataset.required_first_hop_asn` to an
empty value in the config.

## Reproducibility Rules

- Keep the pipeline config-driven through `configs/default.yaml`.
- Preserve FIRE notation in generated artifacts and documentation:
  `Rhat_d`, `Delta_d`, `S_d`, `Pi_d`, and `J_d`.
- Do not fabricate data, labels, or metrics.
- Keep audited and proxy benchmarks strictly separated.
- Use chronological splits to avoid future information leakage.
- Generated tables and reports include metadata such as generation time, data
  version, config version, and git commit hash when available.

## Tests

```bash
python3 -m pytest -q
```

## Additional Documentation

- `docs/system_overview.md`: notation and module-level design
- `docs/data_schema.md`: raw, processed, and prediction artifact schemas
- `docs/experiment_protocol.md`: RQ metrics and reporting rules
