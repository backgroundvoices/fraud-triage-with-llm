"""
Lesson 1 — Your first calls to a local LLM (Ollama + qwen2.5).

Run it:  uv run python lessons/01_hello.py

What you're learning:
  1. How a chat request is shaped (model, messages with roles).
  2. SYSTEM message (durable instructions / persona) vs USER message (the task).
  3. Non-streaming vs streaming, and how to read token usage.

Why this transfers to hosted APIs:
  This "list of role-tagged messages" shape is the industry standard. The
  Anthropic and OpenAI SDKs use the same mental model. Everything you learn
  here about prompting, tools, and structure maps 1:1 to a hosted API later —
  only the client object and model string change.

Mental model: the API is STATELESS. There is no "conversation" stored on the
server — you send the full list of messages every call.
"""

import ollama

# The local Ollama server (we started it with `ollama serve`).
client = ollama.Client(host="http://127.0.0.1:11434")

MODEL = "qwen2.5:3b"  # small, fast, strong at tool-calling + JSON for its size


def basic_call() -> None:
    """One request, one response. The simplest possible shape."""
    print("\n--- basic (non-streaming) ---")
    response = client.chat(
        model=MODEL,
        messages=[
            # SYSTEM = who the model is / durable rules. Applies to the whole chat.
            {"role": "system", "content": "You are a concise assistant for a fraud-operations team."},
            # USER = the actual task input.
            {"role": "user", "content": "In one sentence, what is transaction fraud triage?"},
        ],
    )

    # The assistant's reply text:
    print(response["message"]["content"])

    # Token usage — watch these all through the tutorial. prompt_eval_count = input
    # tokens the model read; eval_count = output tokens it generated.
    print(f"[tokens] in={response.get('prompt_eval_count')} out={response.get('eval_count')}")


def streaming_call() -> None:
    """
    Same request, but streamed. Streaming shows tokens as they're generated —
    important on a CPU where a full response can take several seconds. Each
    chunk carries a small piece of the message.
    """
    print("\n--- streaming ---")
    stream = client.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a concise assistant for a fraud-operations team."},
            {"role": "user", "content": "List 3 signals that a card transaction might be fraudulent."},
        ],
        stream=True,
    )

    last = None
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
        last = chunk  # the final chunk carries the usage totals

    if last is not None:
        print(f"\n[tokens] in={last.get('prompt_eval_count')} out={last.get('eval_count')}")


if __name__ == "__main__":
    try:
        client.show(MODEL)  # fails if the model isn't pulled yet
    except Exception:
        raise SystemExit(
            f"Model '{MODEL}' isn't available yet.\n"
            f"Pull it first:  ollama pull {MODEL}\n"
            f"And make sure the server is running:  ollama serve"
        )
    basic_call()
    streaming_call()
