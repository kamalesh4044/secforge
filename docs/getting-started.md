# Getting started

Everything you need to install SecForge and run your first fine-tune.

## Prerequisites

- **Python 3.10+** (3.12 recommended)
- **pip** and, ideally, a virtual environment
- Optional: an NVIDIA GPU with ≥4 GB VRAM (fine for the 1.5B model). No GPU?
  Use the [Colab notebook](../colab/train.ipynb) — free T4.

## Install

```bash
git clone https://github.com/kamalesh4044/secforge.git
cd secforge
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -e ".[train,dev]"
```

> `.` installs the package plus the `train` (torch/transformers/peft) and
> `dev` (pytest/ruff/mypy) extras. To keep the install light for dataset work
> only, use `pip install -e .`.

## Verify the install

```bash
secforge --version
```

## Run the pipeline

### 1. Prepare a dataset

The repo ships a small seed dataset so you can run everything offline:

```bash
secforge prepare --local data/raw/seed_examples.jsonl --out data/processed
```

This writes `data/processed/train.jsonl` and `valid.jsonl` (system/user/assistant format).
For real training data, see [data.md](data.md).

### 2. Train (QLoRA)

```bash
secforge train
```

Defaults are tuned for a ~4 GB GPU with the 1.5B model. Adjust for bigger
models/hardware — see [training.md](training.md).

### 3. Merge the adapter

```bash
secforge merge
```

Produces `models/secforge-merged/` (base weights + adapter merged into one model).

### 4. Use it

```bash
# Interactive chat
secforge chat --model models/secforge-merged

# Evaluate on the held-out split
secforge eval --model models/secforge-merged

# Serve an OpenAI-compatible API
secforge serve --model models/secforge-merged --port 8000
```

Point an OpenAI-compatible client at it:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
```

The ai-toolkit CLIs already honor `OPENAI_BASE_URL`, so your tuned model can
back `ai-chat`, `ai-commit`, `codebase-qna`, and `translate-cli` directly.

## Common options

Every command has `--help`. Examples:

| Command | Purpose |
| --- | --- |
| `secforge train --model Qwen/Qwen2.5-Coder-3B-Instruct --epochs 3` | Train a larger model |
| `secforge train --max-steps 50` | Short training run (debugging) |
| `secforge eval --num 50 --out outputs/eval.json` | Evaluate 50 examples, write a report |
| `secforge serve --host 0.0.0.0 --port 9000` | Expose the API on the network |

## Next steps

- [architecture.md](architecture.md) — how the code is organized
- [training.md](training.md) — hyperparameters and VRAM guidance
- [data.md](data.md) — where to get real security/coding data
- [deployment.md](deployment.md) — GGUF/Ollama and Docker
