"""
fraud-triage service — the capstone of this tutorial.

Assembles the three lessons into one function:
  - lesson 1: the request/response shape
  - lesson 3: a TOOL-USE LOOP that gathers evidence (history, velocity, geo)
  - lesson 2: a STRUCTURED, schema-validated decision at the end

Design decision (from the lesson 3 hallucination): the model cannot be trusted
to report which evidence it used — a small model will cite a geo score it never
looked up. So the SERVICE records every real tool result itself and returns it
alongside the model's decision. `TriageResult.decision` is what the model said;
`TriageResult.evidence` is what actually happened. An eval step (a natural
extension of this tutorial) checks one against the other.

Two-phase flow, each call single-purpose:
  1. gather_evidence(): loop with `tools=` until the model stops asking for them.
  2. decide(): one final call with `format=` (no tools) to force valid JSON.

Run the demo:  uv run python src/triage.py
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import ollama
from pydantic import BaseModel, Field

MODEL = "qwen2.5:3b"


# ---- The decision schema (lesson 2) ----------------------------------------
class RiskTier(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Action(str, Enum):
    approve = "approve"
    review = "review"
    block = "block"


class TriageDecision(BaseModel):
    risk_tier: RiskTier
    confidence: int = Field(ge=0, le=100, description="Confidence 0-100 that the risk_tier is correct")
    rationale: str = Field(description="One or two sentences citing the evidence gathered")
    recommended_action: Action


# ---- The tools (lesson 3): stubbed lookups into your systems ----------------
def lookup_customer_history(customer_id: str) -> str:
    """Typical spend + home country + account age + past chargebacks."""
    profiles = {
        "C-1": "avg_txn=$60, home_country=US, account_age=6y, chargebacks=0",
        "C-2": "avg_txn=$25, home_country=US, account_age=3mo, chargebacks=1",
    }
    return profiles.get(customer_id, f"no history on file for {customer_id}")


def check_velocity_rules(customer_id: str) -> str:
    """How many transactions this customer ran in the last 10 minutes."""
    counts = {"C-1": 1, "C-2": 5}
    return f"{counts.get(customer_id, 0)} transactions in the last 10 minutes"


def geo_risk_score(country: str) -> str:
    """A 0-100 fraud-risk score for the shipping/merchant country."""
    scores = {"US": 10, "CA": 15, "NG": 80, "RU": 85}
    return f"geo_risk={scores.get(country.upper(), 50)}/100 for {country.upper()}"


# The registry is the allow-list: the model can only invoke names present here.
TOOL_IMPLS: dict[str, Callable[..., str]] = {
    "lookup_customer_history": lookup_customer_history,
    "check_velocity_rules": check_velocity_rules,
    "geo_risk_score": geo_risk_score,
}

TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer_history",
            "description": "Get a customer's typical spend, home country, account age, and past chargebacks.",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "string", "description": "The customer id, e.g. C-1"}},
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_velocity_rules",
            "description": "Count how many transactions this customer made in the last 10 minutes (velocity signal).",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "string", "description": "The customer id, e.g. C-1"}},
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "geo_risk_score",
            "description": "Get a 0-100 fraud-risk score for a country (shipping destination or merchant location).",
            "parameters": {
                "type": "object",
                "properties": {"country": {"type": "string", "description": "ISO country code, e.g. US, NG"}},
                "required": ["country"],
            },
        },
    },
]

SYSTEM = """You are a fraud-triage engine for card transactions. First gather
evidence with the tools: pull the customer's history, check their transaction
velocity, and score the geo risk of the destination. Base your decision only on
the evidence you retrieve — do not assume values you have not looked up."""

DECIDE_PROMPT = """Now output the final triage decision as JSON. Set confidence
as an integer 0-100. The rationale must be one or two sentences citing the
specific evidence you retrieved."""

# LESSON (captured from a real run): with no output cap, qwen2.5:3b ran away to
# 16k+ tokens on a single generation and never returned. `max_steps` bounds the
# number of turns, not tokens WITHIN a turn — so cap generation length per call.
# This is Ollama's `num_predict`, the analog of a hosted API's `max_tokens`
# (e.g. Anthropic / OpenAI). Keep DECIDE generous enough to hold complete JSON
# (a truncated object fails to parse).
GATHER_NUM_PREDICT = 512  # a tool call + brief reasoning
DECIDE_NUM_PREDICT = 300  # the small decision JSON, with headroom


# ---- The service ------------------------------------------------------------
@dataclass(frozen=True)
class Evidence:
    tool: str
    arguments: dict[str, object]
    result: str


@dataclass(frozen=True)
class TriageResult:
    decision: TriageDecision
    evidence: tuple[Evidence, ...]  # the REAL tool results, recorded by the service
    steps: int  # how many tool calls were made


def run_tool(name: str, arguments: dict[str, object]) -> str:
    """Execute one requested tool, or return an error string for the model to recover from."""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return f"ERROR: no tool named '{name}'"
    return impl(**arguments)


def gather_evidence(
    client: ollama.Client,
    model: str,
    transaction: str,
    max_steps: int,
) -> tuple[list[dict[str, object]], tuple[Evidence, ...]]:
    """Run the tool-use loop until the model stops asking for tools.

    Returns the message history (to hand to decide()) and the ground-truth
    evidence the service actually retrieved.
    """
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Transaction:\n{transaction}"},
    ]
    collected: list[Evidence] = []

    for _ in range(max_steps):
        response = client.chat(
            model=model,
            messages=messages,
            tools=TOOLS,
            options={"num_predict": GATHER_NUM_PREDICT},
        )
        message = response["message"]
        messages.append(message)

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            return messages, tuple(collected)

        for call in tool_calls:
            name = call["function"]["name"]
            arguments = dict(call["function"]["arguments"])
            result = run_tool(name, arguments)
            collected.append(Evidence(tool=name, arguments=arguments, result=result))
            messages.append({"role": "tool", "content": result, "tool_name": name})

    return messages, tuple(collected)


def decide(
    client: ollama.Client,
    model: str,
    messages: list[dict[str, object]],
) -> TriageDecision:
    """Force a schema-valid decision from the gathered conversation (no tools)."""
    messages = messages + [{"role": "user", "content": DECIDE_PROMPT}]
    response = client.chat(
        model=model,
        messages=messages,
        format=TriageDecision.model_json_schema(),
        options={"temperature": 0, "num_predict": DECIDE_NUM_PREDICT},
    )
    return TriageDecision.model_validate_json(response["message"]["content"])


def triage(
    client: ollama.Client,
    model: str,
    transaction: str,
    max_steps: int,
) -> TriageResult:
    """Gather evidence, then return a schema-validated decision plus that evidence."""
    messages, evidence = gather_evidence(client, model, transaction, max_steps)
    decision = decide(client, model, messages)
    return TriageResult(decision=decision, evidence=evidence, steps=len(evidence))


SAMPLES = [
    "Customer C-1: $58 at their usual grocery store, shipping US, chip present.",
    "Customer C-2: $2,900 online electronics, shipping to NG, card-not-present.",
]

if __name__ == "__main__":
    client = ollama.Client(host="http://127.0.0.1:11434")
    try:
        client.show(MODEL)
    except Exception:
        raise SystemExit(
            f"Model '{MODEL}' isn't available yet.\n"
            f"Pull it first:  ollama pull {MODEL}\n"
            f"And make sure the server is running:  ollama serve"
        )

    for tx in SAMPLES:
        result = triage(client, MODEL, tx, max_steps=6)
        d = result.decision
        print("\nTX:", tx)
        print(f"  risk_tier   = {d.risk_tier.value}")
        print(f"  confidence  = {d.confidence}/100")
        print(f"  action      = {d.recommended_action.value}")
        print(f"  rationale   = {d.rationale}")
        print(f"  evidence retrieved ({len(result.evidence)}):")
        for e in result.evidence:
            print(f"    - {e.tool}({e.arguments}) -> {e.result}")
