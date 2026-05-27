"""Schema definitions for constrained LLM RCA output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LLMRCAOutput:
    anomaly_decision: bool
    anomaly_severity: str
    suspicious_nodes: list[str]
    suspicious_links: list[str]
    concise_rationale: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_decision": bool(self.anomaly_decision),
            "anomaly_severity": str(self.anomaly_severity),
            "suspicious_nodes": list(self.suspicious_nodes),
            "suspicious_links": list(self.suspicious_links),
            "concise_rationale": str(self.concise_rationale),
            "confidence": float(self.confidence),
        }


def validate_output(payload: dict[str, Any]) -> LLMRCAOutput:
    return LLMRCAOutput(
        anomaly_decision=bool(payload.get("anomaly_decision", False)),
        anomaly_severity=str(payload.get("anomaly_severity", "low")),
        suspicious_nodes=list(payload.get("suspicious_nodes", [])),
        suspicious_links=list(payload.get("suspicious_links", [])),
        concise_rationale=str(payload.get("concise_rationale", "")),
        confidence=float(payload.get("confidence", 0.0)),
    )
