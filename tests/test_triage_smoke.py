"""
Smoke test: exercises the real triage service against a live Ollama server.

Not a mock-based unit test — it makes real model calls, so it's skipped when the
server isn't reachable (CI without Ollama, laptop with the server stopped). Its
job is to confirm the whole pipeline holds together: the tool loop runs, real
evidence is recorded, and the final decision validates against the schema.
"""

import ollama
import pytest

from triage import MODEL, Action, RiskTier, triage

HOST = "http://127.0.0.1:11434"


def _server_ready() -> bool:
    try:
        ollama.Client(host=HOST).show(MODEL)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _server_ready(),
    reason=f"Ollama server or model '{MODEL}' not available at {HOST}",
)


def test_high_risk_transaction_gathers_evidence_and_decides() -> None:
    client = ollama.Client(host=HOST)
    result = triage(
        client,
        MODEL,
        "Customer C-2: $2,900 online electronics, shipping to NG, card-not-present.",
        max_steps=6,
    )

    # The decision validated against TriageDecision (triage() would have raised otherwise).
    assert isinstance(result.decision.risk_tier, RiskTier)
    assert isinstance(result.decision.recommended_action, Action)
    assert 0 <= result.decision.confidence <= 100

    # The service recorded real evidence — this is the anti-hallucination guarantee.
    assert len(result.evidence) >= 1
    tools_used = {e.tool for e in result.evidence}
    assert tools_used <= {"lookup_customer_history", "check_velocity_rules", "geo_risk_score"}
