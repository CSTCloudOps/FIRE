import pandas as pd

from src.data.route_instances import segment_route_instances


def test_segment_and_delta():
    obs = pd.DataFrame(
        [
            {
                "destination": "a.com",
                "timestamp_utc": pd.Timestamp("2026-03-01T00:00:00Z"),
                "cycle_order": 0,
                "as_path": ["AS1", "AS2"],
            },
            {
                "destination": "a.com",
                "timestamp_utc": pd.Timestamp("2026-03-01T00:05:00Z"),
                "cycle_order": 1,
                "as_path": ["AS1", "AS2"],
            },
            {
                "destination": "a.com",
                "timestamp_utc": pd.Timestamp("2026-03-01T00:10:00Z"),
                "cycle_order": 2,
                "as_path": ["AS1", "AS3"],
            },
        ]
    )
    enriched, instances = segment_route_instances(obs)
    assert len(instances) == 2
    first = enriched.sort_values("timestamp_utc").iloc[0]
    assert abs(first["Delta_d_seconds"] - 600.0) < 1e-6
