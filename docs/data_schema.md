# Data Schema

## Raw Input

- `traceroute_logs/*.jsonl`
- Each line: one traceroute execution record (`timestamp_utc`, `domain`, `stdout`, `stderr`, ...)

## Processed Artifacts

### Build-time Filter

During `scripts/build_dataset.py`, observations are filtered by:

- minimum path length (`dataset.min_path_len`)
- first non-private hop ASN match (`dataset.required_first_hop_asn`, default `AS7497`)
- optional CIDR->ASN correction (`dataset.asn_prefix_overrides`)

### `data/processed/observations.parquet`

Core columns:

- `timestamp_utc`
- `cycle_id`, `cycle_order`
- `destination`
- `ip_path`
- `as_path`
- `rtt_path`
- `asn_rtt_pairs`
- `path_signature`

### `data/processed/observations_enriched.parquet`

Adds route-instance semantics:

- `instance_id`
- `s_d_i`, `e_d_i`
- `A_d_seconds`
- `R_d_seconds`
- `Delta_d_seconds`
- `censored`

### `data/processed/route_instances.parquet`

Per-instance table:

- `destination`, `instance_id`
- `s_d_i`, `e_d_i`, `censored`
- `L_d_i_seconds`, `L_d_i_cycles`
- `path_signature`, `as_path`

### Topology/Node Features

- `topology_edges.parquet`
- `node_features.parquet`
- `node_signal.parquet`
- `node_embeddings.parquet`

### Lifetime Features

- `lifetime_features.parquet`
- `censored_lower_bounds.parquet`

## Prediction/Evaluation Artifacts

- `results/predictions/lifetime_predictions.parquet`
- `results/predictions/anomaly_scores.parquet`
- `results/predictions/anomaly_events.parquet`
- `results/predictions/rca_results.parquet`
- `results/predictions/recovery_recommendations.parquet`

## Benchmark Separation

- Audited manual template:
  - `data/benchmarks/audited/manual_template.jsonl`
- Proxy benchmark:
  - `data/benchmarks/proxy/proxy_benchmark.jsonl`

Do not mix them when reporting conclusions.
