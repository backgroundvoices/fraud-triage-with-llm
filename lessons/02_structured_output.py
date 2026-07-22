"""
Lesson 2 — Structured output: a decision your code can trust.

Run it:  uv run python lessons/02_structured_output.py

The problem with Lesson 1:
  The model returned PROSE. A fraud pipeline can't branch on a paragraph of
  English — it needs a typed decision: risk_tier, confidence, rationale,
  recommended_action. Regex-parsing free text is how pipelines break in prod.

The fix — constrained decoding:
  We hand the model a JSON SCHEMA (generated from a Pydantic model) via the
  `format=` argument. Ollama constrains generation so the output MUST match the
  schema. We then validate it back into a typed Python object. If it parses,
  downstream code can rely on the shape.

Why this transfers:
  This is exactly what hosted providers call "structured outputs." Anthropic
  (output_config.format) and OpenAI (response_format) do the same thing with a
  different keyword. The skill — model a decision as a schema, then enforce it —
  is identical.
"""

from enum import Enum

import ollama
from pydantic import BaseModel, Field

client = ollama.Client(host="http://127.0.0.1:11434")
MODEL = "qwen2.5:3b"


# ---- 1. Model the decision as a schema -------------------------------------
# An Enum constrains a field to a fixed set of values — the model literally
# cannot return a risk_tier outside this list.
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
    # LESSON: our first try used a 0.0-1.0 float. The model returned 95 (it thinks
    # in percent) and Pydantic's le=1.0 validator rejected it. Constrained decoding
    # enforces TYPE (a number in this field) but not RANGE. Two lessons:
    #   1. Model the schema the way the model naturally thinks (0-100 here).
    #   2. Keep the validator (ge/le) as a SAFETY NET — it caught a bad value.
    confidence: int = Field(ge=0, le=100, description="Confidence 0-100 that the risk_tier is correct")
    rationale: str = Field(description="One or two sentences justifying the decision")
    recommended_action: Action


SYSTEM = """You are a fraud-triage engine for card transactions.
Given a transaction, assess fraud risk and output a decision.
Base the risk on signals like amount, location vs. the customer's usual pattern,
velocity (many transactions in a short time), and merchant risk.
Confidence is an integer from 0 to 100."""


def triage(transaction: str) -> TriageDecision:
    response = client.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Transaction:\n{transaction}"},
        ],
        # THIS is the key line: pass the JSON schema. The model's output is
        # constrained to match it.
        format=TriageDecision.model_json_schema(),
        # temperature 0 → deterministic; we want repeatable decisions, not creativity.
        options={"temperature": 0},
    )

    raw = response["message"]["content"]
    # Validate the JSON string back into a typed object. Raises if it doesn't
    # conform — which, thanks to constrained decoding, it will.
    return TriageDecision.model_validate_json(raw)


SAMPLES = [
    "Amount $12.40 at customer's regular grocery store, 2pm local time, chip present.",
    "Amount $4,300 online electronics, shipping to a new address in another country, "
    "5th transaction on this card in the last 10 minutes, card-not-present.",
    "Amount $85 at a gas station 40 miles from home, first transaction today.",
]

if __name__ == "__main__":
    for tx in SAMPLES:
        decision = triage(tx)
        # `decision` is now a TYPED object — attribute access, not string parsing.
        print("\nTX:", tx[:70], "...")
        print(f"  risk_tier   = {decision.risk_tier.value}")
        print(f"  confidence  = {decision.confidence}/100")
        print(f"  action      = {decision.recommended_action.value}")
        print(f"  rationale   = {decision.rationale}")

        # The payoff: downstream code branches on the TYPE, never on English.
        if decision.recommended_action is Action.block:
            print("  >>> would auto-block this transaction")
