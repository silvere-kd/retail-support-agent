# retail-support-agent

An order support agent for a retail sandbox.

A customer writes in plain language: "cancel the shoes I ordered yesterday."
The agent finds the matching order on that customer's account, asks which one
when more than one fits, and states the exact cancellation for the customer to
confirm. Once confirmed, the order status and refund are recorded in the
sandbox.

## Providers

The agent reaches models through [litellm](https://github.com/BerriAI/litellm),
so it runs on any provider litellm supports. Ollama is the default.

One module, `src/llm.py`, holds every call into litellm. Switching provider
means changing a model string, and the tests never reach it.

## Layout

| Path | Holds |
|------|-------|
| `config.yaml` | Every runtime setting: model, limits, paths. |
| `src/config.py` | Loads `config.yaml` into Pydantic models. |
| `src/eligibility.py` | Pure cancellation rules. No database, no model. |
| `src/store.py` | The sandbox database and the committed writes. |
| `src/tools.py` | The read-only tool surface shown to the model. |
| `src/loop_guard.py` | Stops a repeated call against unchanged state. |
| `src/workflow.py` | Proposes a cancellation, then commits a confirmed one. |
| `src/llm.py` | The only call site into litellm. Swapped for a stub in tests. |
| `src/agent.py` | The conversation loop, with tools scoped per stage. |
| `src/trace.py` | Per-step record of calls, arguments and latency. |
| `eval/scenarios/` | Fixed customer replies, so a run repeats exactly. |

## Data

The order records, product catalogue and written policy come from
[tau2-bench](https://github.com/sierra-research/tau2-bench) (MIT), which supplies
500 customers, 1,000 orders, 50 products and a 136-line retail policy. None of
it is vendored here. Fetch it into `data/`, which `.gitignore` excludes, before
running the app:

```bash
bash scripts/fetch_data.sh
```

The script pins one tau2-bench commit and verifies each file's sha256, so the
records cannot change under a run. The tests need none of it; they build their
own fixtures.

## Tests

```bash
uv sync
uv run pytest
```

Tests run with no model and no network. The agent tests inject a stub transport;
the store tests each write their own SQLite file under pytest's `tmp_path`.
