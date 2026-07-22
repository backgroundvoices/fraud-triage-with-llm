# Build an LLM-Powered App — Locally, from Scratch

A hands-on, follow-along tutorial for learning how real LLM applications are
built: **prompting → structured outputs → tool calling → an assembled service**.
Everything runs **100% locally and for free** on [Ollama](https://ollama.com)
with a small open model — no API key, no cloud account, no cost.

The running example is a **transaction fraud-triage assistant**: given a card
transaction, it gathers evidence with tools and returns a typed risk decision
(`approve` / `review` / `block`). The *domain* is just a vehicle — the *skills*
(structured outputs, the tool-use loop, evidence tracking, output caps) transfer
directly to any LLM app and to hosted APIs like Anthropic or OpenAI.

## What you'll learn

| Lesson | Concept |
|---|---|
| `lessons/01_hello.py` | The request/response shape: system vs user messages, streaming, reading token usage. The API is **stateless** — you send the full history every call. |
| `lessons/02_structured_output.py` | **Structured outputs**: hand the model a JSON schema and get back a typed, validated object your code can branch on — instead of parsing English. |
| `lessons/03_tools.py` | **Tool calling** and the **tool-use loop**: the model asks for a function, *your* code runs it and feeds the result back, repeat until it's done. This is the foundation of every agent. |
| `src/triage.py` | The **assembled service**: the tool loop gathers evidence, then a schema-validated decision comes out — and the service records the *real* tool results so a decision can be checked against ground truth. |

Each file is heavily commented and teaches one idea. Read them in order.

## Prerequisites

- **A computer** running macOS, Linux, or Windows. A GPU is optional — everything
  works on CPU (just slower; expect a few seconds per model call).
- **~4 GB free disk** for the model.
- Comfort running commands in a terminal. No prior LLM experience needed.

You'll install two tools below: **Ollama** (runs the model) and **uv** (manages
Python and dependencies).

## Setup

### 1. Install Ollama and start the server

Ollama runs the language model on your machine.

- **macOS / Windows**: download the installer from <https://ollama.com/download>.
- **Linux**:
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```

Then start the server and leave it running in its own terminal:

```bash
ollama serve
```

> On macOS/Windows the desktop app may already run the server in the background —
> if `ollama serve` says the address is already in use, it's already up.

### 2. Pull the model (one time)

In a second terminal:

```bash
ollama pull qwen2.5:3b
```

`qwen2.5:3b` is a small (~2 GB) open model that's surprisingly good at JSON and
tool-calling for its size. See [Choosing a different model](#choosing-a-different-model).

### 3. Install uv and the project dependencies

[uv](https://docs.astral.sh/uv/) installs the right Python and all packages into
a local virtual environment.

- **macOS / Linux**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell)**:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Then, from the project folder:

```bash
uv sync
```

That's it — `uv sync` creates `.venv/` and installs `ollama`, `pydantic`, and
`pytest`. You never need to activate the venv; `uv run` handles it.

## Run it

With `ollama serve` running and the model pulled:

```bash
# The lessons — run them in order and read the code as you go
uv run python lessons/01_hello.py
uv run python lessons/02_structured_output.py
uv run python lessons/03_tools.py

# The assembled service — a full triage on two sample transactions
uv run python src/triage.py

# The smoke test (auto-skips if Ollama isn't running)
uv run pytest -q
```

Example output from `src/triage.py`:

```
TX: Customer C-2: $2,900 online electronics, shipping to NG, card-not-present.
  risk_tier   = high
  confidence  = 85/100
  action      = review
  rationale   = 5 transactions in the last 10 minutes and a geo risk of 80/100 for NG...
  evidence retrieved (3):
    - lookup_customer_history({'customer_id': 'C-2'}) -> avg_txn=$25, ...
    - check_velocity_rules({'customer_id': 'C-2'}) -> 5 transactions in the last 10 minutes
    - geo_risk_score({'country': 'NG'}) -> geo_risk=80/100 for NG
```

## How the service works

`src/triage.py` runs a **two-phase flow**, each model call doing one job:

1. **Gather** (`gather_evidence`): loop with `tools=` — the model requests
   `lookup_customer_history`, `check_velocity_rules`, `geo_risk_score`; your code
   executes each stub and feeds the result back — until the model stops asking.
2. **Decide** (`decide`): one final call with `format=` (a JSON schema, no tools)
   that forces a valid, typed `TriageDecision`.

```mermaid
flowchart TB
  TX["Transaction<br/>customer · amount · geo"]:::io
  TX --> M1

  subgraph GATHER["PHASE 1 — gather evidence · tool-use loop"]
    direction TB
    M1["LLM · qwen2.5:3b<br/>which tool do I need?"]:::llm
    GATE{"tool call<br/>requested?"}:::gate
    RUN["your code · run_tool()<br/>execute + record"]:::code
    TOOLS["tools (stubs)<br/>lookup_customer_history<br/>check_velocity_rules<br/>geo_risk_score"]:::tool
    M1 --> GATE
    GATE -- "yes" --> RUN
    RUN --> TOOLS
    TOOLS -- "result → back to model" --> M1
  end

  EV[("evidence<br/>ground-truth tool results")]:::store
  RUN -. "record" .-> EV
  GATE -- "no · done" --> M2

  subgraph DECIDE["PHASE 2 — decide · schema-constrained"]
    direction TB
    M2["LLM · qwen2.5:3b<br/>format = JSON schema"]:::llm
    JSON["TriageDecision<br/>risk_tier · confidence · action"]:::code
    M2 --> JSON
  end

  OUT["TriageResult<br/>decision + evidence"]:::io
  JSON --> OUT
  EV --> OUT

  classDef io fill:#16202b,stroke:#16202b,color:#ffffff;
  classDef llm fill:#0f766e,stroke:#0b5c56,color:#ffffff;
  classDef code fill:#334155,stroke:#1e293b,color:#ffffff;
  classDef tool fill:#e2e8f0,stroke:#94a3b8,color:#16202b;
  classDef gate fill:#ffffff,stroke:#94a3b8,color:#334155;
  classDef store fill:#b45309,stroke:#8a3f07,color:#ffffff;
```

Colors: **teal = the LLM**, **slate = your code**, **amber = recorded evidence**,
ink = in/out. The model→your-code handoff (teal→slate) is the trust boundary —
the model *names* a tool, your code *decides whether to run it*.

## Three lessons baked into the code

These are real issues hit while building this, captured as `LESSON` comments so
you see the *why*, not just the fix:

1. **Model the schema the way the model thinks.** Asking for `confidence` as a
   `0.0–1.0` float failed — the model returned `95` (it thinks in percent). Use
   `0–100`, and keep the Pydantic validator as a safety net. (`lessons/02`)
2. **Cap the output length.** With no cap, the small model can run away —
   generating 16,000+ tokens on a single call and never returning. `max_steps`
   bounds the *number* of turns; Ollama's `num_predict` (the analog of a hosted
   API's `max_tokens`) bounds tokens *within* a turn. (`src/triage.py`)
3. **Don't trust a rationale — verify it.** A small model will *cite* evidence it
   never actually looked up. So the service records the real tool results itself
   and returns them alongside the decision, so the rationale can be checked
   against ground truth. (`lessons/03`, `src/triage.py`)

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Model 'qwen2.5:3b' isn't available yet` | Run `ollama pull qwen2.5:3b`, and make sure `ollama serve` is running. |
| `ConnectionError` / connection refused | The Ollama server isn't up. Start it: `ollama serve`. |
| Tests all say `skipped` | Expected when Ollama isn't reachable — the smoke test makes real calls. Start the server and re-run. |
| Very slow (many seconds per call) | Normal on CPU. It still works. A machine with a GPU is much faster. |
| Model skips tools or invents a number | Small-model behavior — see lesson 3. Try the stronger `qwen2.5:7b`. |

## Choosing a different model

The model id is a constant near the top of each file (`MODEL = "qwen2.5:3b"`).
Swap it for any tool-capable Ollama model you've pulled — e.g. `qwen2.5:7b` for
stronger, more reliable tool-calling:

```bash
ollama pull qwen2.5:7b
```

The mental model is portable: the same message shape, schema, and tool-loop map
onto hosted APIs — only the client object and model string change.

## Project layout

```
.
├── README.md
├── pyproject.toml          # dependencies + pytest config
├── lessons/
│   ├── 01_hello.py         # request shape, streaming, tokens
│   ├── 02_structured_output.py  # JSON schema → typed decision
│   └── 03_tools.py         # tool definitions + the tool-use loop
├── src/
│   └── triage.py           # the assembled service
└── tests/
    └── test_triage_smoke.py     # real-call smoke test (skips if Ollama is down)
```

## Where to go next

Natural extensions once you've worked through this:

- **Turn it into an agent**: let the model investigate a flagged case end-to-end,
  with a **human-in-the-loop approval gate** before any high-impact action
  (`block`). The tool boundary in lesson 3 is exactly where that gate slots in.
- **Add retrieval (RAG)**: ground decisions in a policy/rules document the model
  retrieves from, instead of only stubbed lookups.
- **Add an eval harness**: build a small labeled set and score accuracy plus the
  rationale-vs-evidence check from lesson 3 — the highest-leverage habit for
  taking an LLM feature from "demo" to "trustworthy."
- **Port to a hosted API**: swap the Ollama client for Anthropic or OpenAI. The
  concepts are identical; only the client and model string differ.

## License

MIT — see [LICENSE](LICENSE). Use it, fork it, teach with it.
