"""LLM clients for structured RCA reasoning."""

from __future__ import annotations

import json
import os
from typing import Any

from src.llm.schema import LLMRCAOutput, validate_output


class MockLLMClient:
    """Offline mock client: deterministic and non-fabricated."""

    def reason(self, evidence: dict[str, Any], pre_rank: dict[str, Any]) -> LLMRCAOutput:
        score = float(evidence.get("anomaly_score", 0.0))
        if score >= 2.0:
            severity = "high"
        elif score >= 1.2:
            severity = "medium"
        else:
            severity = "low"

        nodes = pre_rank.get("suspicious_nodes", [])
        links = pre_rank.get("suspicious_links", [])
        rationale = (
            "Structured mock reasoning over evidence schema only. "
            f"Top entities follow deterministic rule ranking; anomaly_score={score:.3f}."
        )
        return LLMRCAOutput(
            anomaly_decision=score >= 1.0,
            anomaly_severity=severity,
            suspicious_nodes=nodes,
            suspicious_links=links,
            concise_rationale=rationale,
            confidence=min(0.95, 0.45 + 0.1 * min(5, len(nodes) + len(links))),
        )


class OpenAIClient:
    """Optional online client with constrained JSON output.

    Falls back to mock if API key is unavailable or request fails.
    """

    def __init__(self, model: str = "gpt-4.1-mini", base_url: str | None = None) -> None:
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "").strip() or None
        self._mock = MockLLMClient()

    def reason(self, evidence: dict[str, Any], pre_rank: dict[str, Any]) -> LLMRCAOutput:
        if not self.api_key:
            return self._mock.reason(evidence, pre_rank)

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            schema_input = {
                "evidence": {
                    "destination": evidence.get("destination"),
                    "timestamp": str(evidence.get("timestamp_utc")),
                    "anomaly_score": evidence.get("anomaly_score"),
                    "new_nodes": evidence.get("new_nodes"),
                    "new_links": evidence.get("new_links"),
                    "divergence_boundary": evidence.get("divergence_boundary"),
                    "shared_anomaly_entities": evidence.get("shared_anomaly_entities"),
                    "local_rtt_shift": evidence.get("local_rtt_shift"),
                    "candidate_entities": evidence.get("candidate_entities"),
                    "per_candidate_feature_vector": evidence.get("per_candidate_feature_vector"),
                },
                "deterministic_pre_rank": pre_rank,
                "required_output_fields": [
                    "anomaly_decision",
                    "anomaly_severity",
                    "suspicious_nodes",
                    "suspicious_links",
                    "concise_rationale",
                    "confidence",
                ],
            }
            prompt = (
                "You must reason only over the provided schema input. "
                "Return strict JSON object with required output fields. "
                "Do not add extra fields."
            )

            # Try Responses API first.
            try:
                resp = client.responses.create(
                    model=self.model,
                    input=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(schema_input, ensure_ascii=False)},
                    ],
                    text={"format": {"type": "json_object"}},
                )
                text = resp.output_text
                payload = json.loads(text)
                return validate_output(payload)
            except Exception:
                # Fallback for OpenAI-compatible gateways that only expose Chat Completions.
                chat = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(schema_input, ensure_ascii=False)},
                    ],
                    response_format={"type": "json_object"},
                )
                text = chat.choices[0].message.content or "{}"
                payload = json.loads(text)
                return validate_output(payload)
        except Exception:
            return self._mock.reason(evidence, pre_rank)
