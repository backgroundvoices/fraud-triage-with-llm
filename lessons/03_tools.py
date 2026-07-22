"""
Lesson 3 — Tool calling: let the model gather the facts it needs.

Run it:  uv run python lessons/03_tools.py

The problem with Lessons 1 & 2:
  The model could only reason over the text you handed it. A real fraud engine
  doesn't have the customer's history, velocity counts, or geo risk in the
  prompt — that data lives in your systems. The model needs a way to ASK for it.

The fix — tool calling:
  You describe some functions (name + JSON schema) and pass them as `tools`.
  The model, instead of answering, can reply "call check_velocity_rules with
  {customer_id: C-1}". YOUR code runs that function and feeds the result back.
  The model then continues with the new information. This request -> tool_call
  -> execute -> result -> continue cycle is the TOOL-USE LOOP, and it's the
  foundation of every agent (a full agent is a natural next step on top of it).

Why this transfers (the hosted-API mapping):
  Same skill, different keyword. Ollama returns `message.tool_calls` and you
  reply with a `role: "tool"` message. Anthropic returns `tool_use` content
  blocks with `stop_reason == "tool_use"`, and you reply with a `tool_result`
  block (carrying the tool_use_id) inside a user turn. The loop shape — keep
  going until the model stops asking for tools — is identical on both.

Mental model: the model never runs your code. It only NAMES a function and its
arguments; executing it (and deciding whether it's even allowed) is your job.
That boundary is exactly where a human-in-the-loop approval gate would live.
"""

from typing import Callable

import ollama

client = ollama.Client(host="http://127.0.0.1:11434")
MODEL = "qwen2.5:3b"  # 3b does basic tool-calling; qwen2.5:7b is stronger if it wanders


# ---- 1. The tools: plain Python functions that hit your (stubbed) systems ----
# In production these query a database or service. Here they return canned data
# keyed off the input so the lesson runs with no dependencies. They are pure
# functions of their arguments — easy to test, and the model can't do anything
# except ask for them by name.
def lookup_customer_history(customer_id: str) -> str:
    """Typical spend + home country + account age for a customer."""
    profiles = {
        "C-1": "avg_txn=$60, home_country=US, account_age=6y, chargebacks=0",
        "C-2": "avg_txn=$25, home_country=US, account_age=3mo, chargebacks=1",
    }
    return profiles.get(customer_id, f"no history on file for {customer_id}")


def check_velocity_rules(customer_id: str) -> str:
    """How many transactions this customer ran in the last 10 minutes."""
    counts = {"C-1": 1, "C-2": 5}
    n = counts.get(customer_id, 0)
    return f"{n} transactions in the last 10 minutes"


def geo_risk_score(country: str) -> str:
    """A 0-100 fraud-risk score for the shipping/merchant country."""
    scores = {"US": 10, "CA": 15, "NG": 80, "RU": 85}
    score = scores.get(country.upper(), 50)
    return f"geo_risk={score}/100 for {country.upper()}"


# The dispatch table: the model can only invoke names that appear here.
# This registry IS your allow-list — it's the enforcement point, not the schema.
TOOL_IMPLS: dict[str, Callable[..., str]] = {
    "lookup_customer_history": lookup_customer_history,
    "check_velocity_rules": check_velocity_rules,
    "geo_risk_score": geo_risk_score,
}


# ---- 2. The tool schemas: how the model learns each tool exists -------------
# Ollama uses the OpenAI-style {"type": "function", "function": {...}} wrapper.
# Anthropic drops the wrapper and puts name/description/input_schema at the top
# level — same three pieces of information. The `description` fields are prompt
# text: the model reads them to decide WHICH tool to call and WHEN.
TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer_history",
            "description": "Get a customer's typical spend, home country, account age, and past chargebacks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string", "description": "The customer id, e.g. C-1"},
                },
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
                "properties": {
                    "customer_id": {"type": "string", "description": "The customer id, e.g. C-1"},
                },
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
                "properties": {
                    "country": {"type": "string", "description": "ISO country code, e.g. US, NG"},
                },
                "required": ["country"],
            },
        },
    },
]


SYSTEM = """You are a fraud-triage engine. Before deciding, gather evidence with
the tools: pull the customer's history, check their transaction velocity, and
score the geo risk of the destination. Then give a one-line recommendation:
approve, review, or block, with a short reason citing the evidence."""


def run_tool(name: str, arguments: dict[str, object]) -> str:
    """Execute one tool the model asked for, or report an unknown-tool error.

    The error string is returned to the model as the tool result (not raised) —
    that's the loop's recovery path: the model sees the failure and can retry
    with a valid tool. This mirrors Anthropic's tool_result `is_error: true`.
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return f"ERROR: no tool named '{name}'"
    return impl(**arguments)


def triage(transaction: str, max_steps: int) -> str:
    """Run the tool-use loop until the model stops asking for tools."""
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Transaction:\n{transaction}"},
    ]

    for _ in range(max_steps):
        response = client.chat(model=MODEL, messages=messages, tools=TOOLS)
        message = response["message"]

        # Always append the assistant's turn — it holds the tool_calls the next
        # request needs for context (same rule as Anthropic: echo the assistant
        # turn back before the tool results).
        messages.append(message)

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            # No tools requested -> this is the final answer. Loop ends.
            return message["content"]

        # Execute every tool the model asked for and feed each result back as a
        # `role: "tool"` message tagged with the tool's name.
        for call in tool_calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            result = run_tool(name, arguments)
            print(f"  [tool] {name}({dict(arguments)}) -> {result}")
            messages.append({"role": "tool", "content": result, "tool_name": name})

    return "STOPPED: hit the step limit without a final answer"


# LESSON (captured from a real run): the loop is correct, but the MODEL is the
# weak link. On the C-1 sample, qwen2.5:3b called only lookup_customer_history,
# then FABRICATED a geo-risk score ("35, low") instead of calling geo_risk_score
# — right answer (approve), partly invented reason. Two takeaways:
#   1. Small models skip evidence and hallucinate the gap. qwen2.5:7b is more
#      thorough; a stronger / hosted model closes this.
#   2. You cannot trust a decision just because it cites evidence — it may not
#      have retrieved it. An eval must check that every claimed signal maps to an
#      actual tool result. This is why evals are non-optional.
SAMPLES = [
    "Customer C-1: $58 at their usual grocery store, shipping US, chip present.",
    "Customer C-2: $2,900 online electronics, shipping to NG, card-not-present.",
]

if __name__ == "__main__":
    try:
        client.show(MODEL)  # fails if the model isn't pulled yet
    except Exception:
        raise SystemExit(
            f"Model '{MODEL}' isn't available yet.\n"
            f"Pull it first:  ollama pull {MODEL}\n"
            f"And make sure the server is running:  ollama serve"
        )

    for tx in SAMPLES:
        print("\nTX:", tx)
        decision = triage(tx, max_steps=6)
        print("  DECISION:", decision)
