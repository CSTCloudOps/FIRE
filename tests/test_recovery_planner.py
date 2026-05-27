import pandas as pd

from src.recovery.planner import rank_recovery_candidates


def test_recovery_ranking_prefers_lower_risk():
    cands = pd.DataFrame(
        [
            {
                "destination": "x.com",
                "path_signature": "AS1->AS2->AS3",
                "path_example": ["AS1", "AS2", "AS3"],
                "frequency": 10,
                "reliability": 0.8,
            },
            {
                "destination": "x.com",
                "path_signature": "AS1->AS4->AS3",
                "path_example": ["AS1", "AS4", "AS3"],
                "frequency": 8,
                "reliability": 0.7,
            },
        ]
    )
    rca = {
        "suspicious_nodes": ["node:AS2"],
        "suspicious_links": ["link:AS1->AS2"],
    }
    ranked = rank_recovery_candidates(
        destination="x.com",
        current_path=["AS1", "AS2", "AS3"],
        cands_df=cands,
        rca_row=rca,
        mode="soft",
        top_k=2,
        avoid_top_n=1,
        lambda1=1.0,
        lambda2=1.0,
        lambda3=0.5,
        lambda4=1.0,
    )
    assert ranked[0]["candidate_path_signature"] == "AS1->AS4->AS3"
