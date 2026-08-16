<div align="center">

# 🔨 SecForge

### Build your own security-aware coding assistant — fine-tune it, chat with it, and run it locally. All yours, no cloud lock-in.

SecForge is a small Python toolkit that turns an open-weight model into a
**security-focused coding assistant** using **QLoRA**. It's built for people
who want to *understand* the whole pipeline — data, fine-tuning, eval, serving —
instead of just renting an API. It runs on a laptop with 4 GB of VRAM
(RTX 2050) and on the free Colab T4.

[![CI](https://github.com/kamalesh4044/secforge/actions/workflows/ci.yml/badge.svg)](https://github.com/kamalesh4044/secforge/actions/workflows/ci.yml)
[![Train smoke](https://github.com/kamalesh4044/secforge/actions/workflows/train-smoke.yml/badge.svg)](https://github.com/kamalesh4044/secforge/actions/workflows/train-smoke.yml)
[![Version](https://img.shields.io/badge/version-0.1.0-6f42c1)](https://github.com/kamalesh4044/secforge/releases)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-3776AB?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/kamalesh4044/secforge/blob/main/LICENSE)
[![Stars](https://img.shields.io/github/stars/kamalesh4044/secforge?style=social)](https://github.com/kamalesh4044/secforge)

</div>

> ## ⚠️ Before you read anything else
>
> **SecForge is for learning, CTF/lab scenarios, secure code review, and
> authorized security testing — nothing else.** Use it only on systems you own
> or have explicit permission to test. If a request is outside that scope, the
> model is trained to decline it. Don't use this to attack people who didn't
> ask for it. See [`SECURITY.md`](SECURITY.md) for the full responsible-use
> policy.

---

## 👋 What is this?

Let's be honest: fine-tuning a model usually feels like a mountain of scattered
scripts, mysterious Colab notebooks, and cargo-culted configs. **SecForge is
the opposite** — one clean pipeline you can read from top to bottom:

```
raw data ──▶ prepare ──▶ train ──▶ merge ──▶ chat / eval / serve
```

Each step is a single command, every piece is documented, and the whole thing
is covered by tests. You don't need to be an ML engineer to use it — you need
curiosity, a bit of data, and a willingness to press Enter.

Under the hood it's a real, installable Python package (`pip install -e .`)
with CI, type checking, and linting. But the *point* is the journey: you'll
learn what QLoRA actually does, what good training data looks like, and how to
ship a model you trained yourself.

---

## ✨ What's inside

| Stage | Command | What it does |
| --- | --- | --- |
| Prepare | `secforge prepare` | Turns messy data (`messages`, `instruction`, `prompt`, even CVEFixes CSV) into clean train/valid JSONL — deduped and size-filtered |
| Train | `secforge train` | 4-bit QLoRA supervised fine-tuning with response-only loss masking; eval tracking along the way |
| Merge | `secforge merge` | Folds the LoRA adapter back into the base model → one file you can share and deploy |
| Evaluate | `secforge eval` | Honest token-overlap F1/Jaccard vs the base model, refusal-rate tracking, JSON report |
| Chat | `secforge chat` | Interactive streaming REPL with memory of the conversation |
| Serve | `secforge serve` | OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`) — works with any OpenAI client, including the [ai-toolkit](https://github.com/kamalesh4044/ai-toolkit) CLIs |

### The boring-but-important engineering

- **`src/` package layout** — installable, one `secforge` meta-CLI plus
  per-command entry points.
- **Lazy heavy imports** — torch/transformers only load when actually needed,
  so `--help`, the tests, and CI stay fast and GPU-free.
- **One config, many machines** — frozen dataclasses driven by `SECFORGE_*`
  env vars. The same code runs on your 4 GB laptop and a free Colab T4.
- **Actually tested** — pytest, ruff, mypy, pre-commit, and a CI pipeline that
  runs them on every push. Plus a CPU train-smoke that proves the training
  loop works before you burn GPU hours.
- **Honest numbers** — no invented benchmarks. `secforge eval` tells you what
  it measures and what it doesn't. Real security accuracy needs human review,
  and we say so out loud.

---

## 🏗️ Architecture (in one picture)

```mermaid
flowchart LR
    A["raw data<br/>(local · HF hub · CVEFixes)"] --> B["secforge prepare"]
    B --> C["train.jsonl / valid.jsonl"]
    C --> D["secforge train<br/>(QLoRA)"]
    D --> E["LoRA adapter"]
    E --> F["secforge merge"]
    F --> G["merged model"]
    G --> H["secforge chat"]
    G --> I["secforge serve<br/>(OpenAI-compatible)"]
    G --> J["secforge eval"]
    I --> K["any OpenAI client<br/>(incl. ai-toolkit)"]
```

The two files worth reading first: `data/format.py` (how training labels mask
everything before the assistant's answer) and `serve/app.py` (how the
OpenAI contract is implemented against a tiny `ModelRuntime` protocol).
More in [`docs/architecture.md`](docs/architecture.md).

---

## 🛠️ Tech stack

| Layer | What we use |
| --- | --- |
| Fine-tuning | QLoRA (4-bit NF4 + LoRA) on `Qwen2.5-Coder-*` via Transformers + PEFT |
| Data | Hugging Face `datasets`, stdlib JSON/CSV |
| Serving | FastAPI + Uvicorn (OpenAI-compatible, SSE streaming) |
| Dev | Python 3.10+, setuptools, ruff, mypy, pytest, pre-commit |
| CI / GPU | GitHub Actions + a Colab notebook for real training runs |

---

## ⚙️ Installation

```bash
git clone https://github.com/kamalesh4044/secforge.git
cd secforge
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e ".[train,dev]"
```

Don't want torch yet? Just install the core:

| Install | What you get |
| --- | --- |
| `pip install -e .` | Core: prepare + serve, no torch required |
| `pip install -e ".[train]"` | + torch/transformers/peft/bitsandbytes |
| `pip install -e ".[train,dev]"` | + pytest/ruff/mypy/pre-commit |

Check it works: `secforge --version`.

---

## ▶️ Quickstart

```bash
# 1. Prepare — fully offline, from the bundled seed data
secforge prepare --local data/raw/seed_examples.jsonl --out data/processed

# 2. Train — defaults fit a ~4 GB GPU (1.5B model); use Colab for 3B/7B
secforge train

# 3. Merge the adapter into the base model
secforge merge

# 4. Use it
secforge chat --model models/secforge-merged
secforge eval --model models/secforge-merged --num 20
secforge serve --model models/secforge-merged --port 8000
```

Want to talk to it with your favorite OpenAI client (including ai-toolkit)?

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=sk-local
export AI_MODEL=models/secforge-merged
ai-chat --once "audit this snippet for SQL injection"
```

---

## 🎯 Hardware guide

| You've got | Start with | Notes |
| --- | --- | --- |
| RTX 2050 / 4 GB | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | Default config; drop `--max-seq` to 1024 if you OOM |
| 8–16 GB (3060/4060, T4) | `Qwen/Qwen2.5-Coder-3B-Instruct` | ~1 h on a T4 for a few thousand examples |
| 16–24 GB | `Qwen/Qwen2.5-Coder-7B-Instruct` | Batch 2 |
| No GPU at all | [Colab free T4](colab/train.ipynb) | Zero cost, zero excuses |

Fancy a bigger model? Just set env vars:

```bash
SECFORGE_MODEL=Qwen/Qwen2.5-Coder-3B-Instruct SECFORGE_EPOCHS=3 secforge train
```

---

## 📊 A word about "performance"

We don't promise magic numbers, because they'd be made up. What you *do* get:

- **Honest eval** — token-overlap F1/Jaccard against your held-out set, plus a
  refusal-rate proxy, and you can compare against the base model. It tells you
  whether your model *learned your data's format and vocabulary* — real-world
  security accuracy needs task-specific benchmarks and human review, and the
  report says so.
- **Reproducible runs** — seeded runs, deduped and size-filtered examples, and
  a pinned CI train-smoke so the pipeline stays green.

---

## 🧪 Development

```bash
pip install -e ".[train,dev]"
pre-commit install

ruff check .            # lint
ruff format --check .   # format
mypy src/secforge       # typecheck (pure modules)
pytest -q               # tests (no GPU / network required)
```

GitHub Actions runs the same gate on every push/PR, plus a dataset smoke test
and a manual CPU train-smoke. See [`.github/workflows/`](.github/workflows).

---

## 🗺️ Roadmap

**Done (v0.1.0):** prepare→train→merge→eval→chat→serve · meta-CLI ·
pytest/ruff/mypy/pre-commit · CI + CPU train-smoke · Colab notebook ·
OpenAI-compatible server.

**Next up:** dataset browser · eval-loss tracking · GGUF/Ollama + Docker
helpers · HF Hub push · structured-output training · RAG retrieval.

These are aspirations, not promises — see [`docs/roadmap.md`](docs/roadmap.md).

---

## 🤝 Contributing

This project is small and every contribution counts — a typo fix, a better
seed example, a docs clarification, a real feature. Please read
[`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) first.

```text
git checkout -b feat/your-feature
# ... make changes + tests ...
ruff check . && mypy src/secforge && pytest -q
git commit -m "feat: ..."
git push -u origin feat/your-feature   # then open a PR against main
```

Found a bug or have an idea? [Open an issue](https://github.com/kamalesh4044/secforge/issues).

---

## 📜 License

[MIT](LICENSE). The base model (Qwen2.5-Coder) is released by Alibaba under its
own [Apache-2.0 terms](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct);
always check the license of any dataset you use.

---

## 👨‍💻 Author

Built and maintained by [**kamalesh4044**](https://github.com/kamalesh4044) —
one curious developer who wanted to actually understand what "fine-tuning"
means.

## ⭐ Support

Star the repo, open issues, send PRs — a small project grows on kindness like
that. And if you train a model you're proud of, share the adapter on the Hub.

---

<div align="center">

*SecForge — your model. Your data. Your terminal.*

</div>
