# Architecture

SecForge is a small, layered Python package. The guiding rule: **pure logic is
importable without a GPU stack**, and heavy libraries (torch, transformers,
peft, bitsandbytes) are imported lazily inside the functions that need them.
That keeps tests, CI, and the meta-CLI fast and dependency-light.

## Package layout

```text
src/secforge/
├── __init__.py          # Public surface (version)
├── __version__.py
├── config.py            # Dataclasses + SECFORGE_* env overrides (no deps)
├── log.py               # Logging setup
├── cli.py               # `secforge` meta-CLI (subcommands)
├── model.py             # Lazy model/tokenizer loading helpers
├── data/
│   ├── loaders.py       # Row normalization (local files, HF hubs, CVEFixes)
│   ├── format.py        # Pure helpers: labels, dedupe, splits
│   └── prepare.py       # `secforge prepare` pipeline
├── train.py             # `secforge train` (QLoRA SFT)
├── merge.py             # `secforge merge` (adapter → merged model)
├── evaluate.py          # `secforge eval` (token-overlap metrics)
├── chat.py              # `secforge chat` (interactive)
└── serve/
    ├── app.py           # FastAPI app (OpenAI-compatible), DI via runtime
    └── runtime.py       # LocalRuntime: loads model, streams completions
```

## Flow

```mermaid
flowchart LR
    A["raw data"] --> B["secforge prepare"]
    B --> C["train.jsonl / valid.jsonl"]
    C --> D["secforge train"]
    D --> E["LoRA adapter"]
    E --> F["secforge merge"]
    F --> G["merged model"]
    G --> H["secforge chat"]
    G --> I["secforge serve (OpenAI-compatible)"]
    G --> J["secforge eval"]
```

## Key design decisions

### Lazy heavy imports

`torch`, `transformers`, `peft`, and `bitsandbytes` are imported **inside
functions**. Consequences:

- `secforge --help` / `--version` works without installing torch.
- `pytest` and `mypy` (scoped to pure modules) run without a GPU.
- The dataset pipeline (`prepare`) has a tiny dependency footprint.

### The shared config

`config.py` exposes frozen dataclasses (`ModelConfig`, `LoraConfig`,
`TrainConfig`, `DataConfig`, `ServeConfig`). Every value reads a `SECFORGE_*`
environment variable at instantiation, so one codebase drives a 4 GB laptop
and a Colab T4:

```bash
SECFORGE_MODEL=Qwen/Qwen2.5-Coder-3B-Instruct SECFORGE_EPOCHS=3 secforge train
```

### Loss masking in `data/format.py`

Training uses the chat template. For each example we tokenize:

1. `prefix` — system + user, with `add_generation_prompt=True` (includes the
   assistant header),
2. `full` — the complete conversation including the assistant reply.

`build_labels` then assigns `-100` (ignored in the loss) to everything before
the response, so the model only learns to produce assistant text:

```python
labels = [-100] * len(prefix) + full[len(prefix) :]
```

### Serving with dependency injection

`create_app(runtime)` accepts anything implementing the `ModelRuntime`
protocol (`ensure_loaded`, `generate`). Tests inject a fake; the real
`LocalRuntime` lazily loads a merged model or adapter. The API speaks
OpenAI's shape (`/v1/models`, `/v1/chat/completions`, SSE streaming) so any
existing OpenAI-compatible client works unchanged.

### Evaluation honesty

`secforge eval` reports token-overlap F1/Jaccard against the reference plus
refusal rate. These confirm the model learned format and vocabulary — they are
explicitly **not** framed as security-accuracy benchmarks. Real validation
requires task-specific evaluation and human review.

## Extending

- **New data source** → add a converter in `data/loaders.py`, document in `docs/data.md`.
- **New metric** → add pure functions in `evaluate.py` with unit tests.
- **New command** → create a module with `register(subparsers)` + `build_parser()` + `main()`; wire it in `cli.py` and add a console script in `pyproject.toml`.
