"""Rule-based coarse-grained root cause ranking."""

from __future__ import annotations

from typing import Any


def _is_node(ent: str) -> bool:
    return ent.startswith("node:")


def _is_link(ent: str) -> bool:
    return ent.startswith("link:")


def rank_candidates_with_rules(evidence: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    """Apply structured priority rules to rank candidate entities."""
    cands = evidence.get("candidate_entities", [])
    phi = evidence.get("per_candidate_feature_vector", {})

    has_new_node = any(phi.get(c, {}).get("is_new_node", 0.0) > 0 for c in cands)
    has_new_link = any(phi.get(c, {}).get("is_new_link", 0.0) > 0 for c in cands)
    stretch_change = len(evidence.get("new_path", [])) - len(evidence.get("previous_path", []))

    scores: dict[str, float] = {c: 0.0 for c in cands}
    reasons: dict[str, list[str]] = {c: [] for c in cands}

    for c in cands:
        f = phi.get(c, {})

        # Rule 1: unseen/new node highest priority.
        if f.get("is_new_node", 0.0) > 0:
            scores[c] += 5.0
            reasons[c].append("R1:new-node")

        # Rule 2: no new node but new link high priority.
        if not has_new_node and f.get("is_new_link", 0.0) > 0:
            scores[c] += 4.0
            reasons[c].append("R2:new-link-without-new-node")

        # Rule 3: high predicted lifetime but upstream switched early.
        if evidence.get("anomaly_score", 0.0) >= 2.0 and (
            f.get("is_first_divergence_boundary", 0.0) > 0 or f.get("is_new_link", 0.0) > 0
        ):
            scores[c] += 3.0
            reasons[c].append("R3:early-switch-near-boundary")

        # Rule 4: bypassed stable segment => boundary priority.
        if f.get("bypasses_historically_stable_segment", 0.0) > 0:
            scores[c] += 3.0
            reasons[c].append("R4:bypassed-stable-segment")

        # Rule 5: shared anomaly entity boost.
        if f.get("shared_across_multiple_anomalies", 0.0) > 0:
            scores[c] += 2.0
            reasons[c].append("R5:shared-across-anomalies")

        # Rule 6: local RTT perturbation near change.
        if f.get("local_temporal_perturbation", 0.0) > 0 and (
            f.get("is_first_divergence_boundary", 0.0) > 0
            or f.get("is_new_node", 0.0) > 0
            or f.get("is_new_link", 0.0) > 0
        ):
            scores[c] += 1.5
            reasons[c].append("R6:local-rtt-shift")

        # Rule 8: significant path stretch => first boundary focus.
        if stretch_change >= 2 and f.get("is_first_divergence_boundary", 0.0) > 0:
            scores[c] += 2.0
            reasons[c].append("R8:path-stretch-boundary")

    # Rule 7: known oscillation only, down-weight all.
    if (not has_new_node) and (not has_new_link):
        for c in cands:
            scores[c] -= 1.0
            reasons[c].append("R7:known-oscillation-lower-priority")

    ranked = sorted(cands, key=lambda x: scores.get(x, 0.0), reverse=True)
    suspicious_nodes = [c for c in ranked if _is_node(c)][:top_k]
    suspicious_links = [c for c in ranked if _is_link(c)][:top_k]

    return {
        "ranked_entities": ranked[:top_k],
        "suspicious_nodes": suspicious_nodes,
        "suspicious_links": suspicious_links,
        "entity_scores": scores,
        "entity_reasons": reasons,
    }
