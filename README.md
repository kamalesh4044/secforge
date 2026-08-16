<div align="center">

# 🔨 SecForge

### Fine-tune a small, security-focused coding LLM — then chat, eval, and serve it locally.

SecForge is a production-shaped Python toolkit that turns an open-weight model
into a security-aware coding assistant with **QLoRA** on consumer hardware
(RTX 2050 → free Colab T4). No cloud APIs, no platform lock-in — your model,
your data, your terminal.

[![CI](https://github.com/kamalesh4044/secforge/actions/workflows/ci.yml/badge.svg)](https://github.com/kamalesh4044/secforge/actions/workflows/ci.yml)
[![Train smoke](https://github.com/kamalesh4044/secforge/actions/workflows/train-smoke.yml/badge.svg)](https://github.com/kamalesh4044/secforge/actions/workflows/train-smoke.yml)
[![Version](https://img.shields.io/badge/version-0.1.0-6f42c1)](https://github.com/kamalesh4044/secforge/releases)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-3776AB?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/kamalesh4044/secforge/blob/main/LICENSE)
[![Stars](https://img.shields.io/github/stars/kamalesh4044/secforge?style=social)](https://github.com/kamalesh4044/secforge)

**Built for learning, CTF/lab work, secure code review, and authorized security testing.**

</div>

---

## 📖 About

SecForge is a complete, well-engineered pipeline for building your own
security-and-coding LLM:

- 📦 **Prepare** — normalize data from local files, Hugging Face hubs, and
  CVEFixes into a clean train/valid split.
- 🎓 **Train** — QLoRA supervised fine-tuning with response-only loss masking,
  eval tracking, and a one-command CPU smoke test.
- 🔀 **Merge** — fold the LoRA adapter back into the base model for a single
  deployable artifact.
- 💬 **Chat / 📊 Eval / 🌐 Serve** — an interactive REPL, honest token-overlap
  metrics, and an **OpenAI-compatible API** (SSE streaming) that any client —
  including the [ai-toolkit](https://github.com/kamalesh4044/ai-toolkit)
  CLIs — can talk to.

Under the hood it is an installable, typed, linted, and tested Python package
with a real CI pipeline. This is not a single script: it is a small product
you can grow.

---

## ✨ Features

### The pipeline

| Stage | Command | What it does |
| --- | --- | --- |
| Dataset | `secforge prepare` | Converts `messages` / `instruction` / `prompt` / CVEFixes-CSV rows into `system`/`user`/`assistant` JSONL, dedupes, splits |
| Train | `secforge train` | 4-bit QLoRA SFT; chat-template tokenization with masked labels; eval every N steps |
| Merge | `secforge merge` | Adapter → standalone merged model (fp16/bf16/fp32) |
| Evaluate | `secforge eval` | Token-overlap F1/Jaccard vs base model, refusal-rate tracking, JSON report |
| Chat | `secforge chat` | Interactive streaming REPL with conversation history |
| Serve | `secforge serve` | `/v1/models` + `/v1/chat/completions` (stream + non-stream) |

### Engineering

- 🧩 **`src/` package layout** — installable via `pip install -e .`, with a
  single `secforge` meta-CLI plus per-command entry points.
- ⚡ **Lazy heavy imports** — torch/transformers/peft load only when needed;
  `--help`, tests, and CI stay fast and GPU-free.
- 🔒 **Lazy config** — frozen dataclasses driven by `SECFORGE_*` env vars; one
  codebase runs on a 4 GB laptop and a Colab T4.
- 🧪 **Tested** — pytest suite (config, data, format/labels, metrics, CLI,
  FastAPI contract), ruff + mypy + pre-commit.
- 🚀 **CI/CD** — GitHub Actions: lint, typecheck, tests, dataset smoke, and a
  CPU train-smoke that validates the whole training loop.

### Responsible by design

The model is guided to decline requests outside authorized testing. The
[`SECURITY.md`](SECURITY.md) and the system prompt make the intended scope
explicit — this toolkit is not for attacking systems you do not own.

---

## 🏗️ Architecture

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

Key module: `data/format.py` implements the training-time loss mask
(`-100` for everything before the assistant response), and `serve/app.py`
implements the OpenAI contract against a `ModelRuntime` protocol so it is
trivially testable. Details in [`docs/architecture.md`](docs/architecture.md).

---

## 🛠️ Tech Stack

| Layer | Technology |
| --- | --- |
| Fine-tuning | QLoRA (4-bit NF4 + LoRA) on `Qwen2.5-Coder-*` via Transformers + PEFT |
| Data | Hugging Face `datasets`, stdlib JSON/CSV |
| Serving | FastAPI + Uvicorn (OpenAI-compatible, SSE) |
| Dev | Python 3.10+, setuptools, ruff, mypy, pytest, pre-commit |
| CI | GitHub Actions (+ Colab notebook for GPU training) |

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

| Install | Includes |
| --- | --- |
| `pip install -e .` | Core (prepare/serve), no torch |
| `pip install -e ".[train]"` | + torch/transformers/peft/bitsandbytes |
| `pip install -e ".[train,dev]"` | + pytest/ruff/mypy/pre-commit |

Verify: `secforge --version`.

---

## ▶️ Quickstart

```bash
# 1. Prepare (offline, from the bundled seed data)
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

Connect an OpenAI-compatible client (including the ai-toolkit CLIs):

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=sk-local
export AI_MODEL=models/secforge-merged
ai-chat --once "audit this snippet for SQL injection"
```

---

## 🎯 Hardware Guide

| Setup | Recommended model | Notes |
| --- | --- | --- |
| RTX 2050 / 4 GB | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | Default config; lower `--max-seq` to 1024 on OOM |
| 8–16 GB (RTX 3060/4060, T4) | `Qwen/Qwen2.5-Coder-3B-Instruct` | ~1 h on a T4 for a few thousand examples |
| 16–24 GB | `Qwen/Qwen2.5-Coder-7B-Instruct` | Batch 2 |
| No GPU | Colab free T4 — [`colab/train.ipynb`](colab/train.ipynb) | Zero cost |

```bash
SECFORGE_MODEL=Qwen/Qwen2.5-Coder-3B-Instruct SECFORGE_EPOCHS=3 secforge train
```

---

## 📊 Performance

No synthetic benchmarks are invented here. What you get instead:

- **Honest eval** — `secforge eval` reports token-overlap F1/Jaccard against
  the held-out set and a refusal-rate proxy, and can baseline against the base
  model. Metrics confirm *format and vocabulary transfer* — real security
  accuracy requires task-specific benchmarks and human review, which is
  stated in the report.
- **Reproducible limits** — every run seeds itself, every example is deduped
  and size-filtered, and the CI train-smoke pins exact steps/model so the
  pipeline stays green.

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

GitHub Actions runs the same quality gate on every push/PR, plus
`data-smoke` and a manual CPU `train-smoke`. See
[`.github/workflows/`](.github/workflows).

---

## 🗺️ Roadmap

**Done (v0.1.0):** full prepare→train→merge→eval→chat→serve pipeline ·
meta-CLI · pytest/ruff/mypy/pre-commit · CI + CPU train-smoke · Colab notebook ·
OpenAI-compatible server.

**Next:** dataset browser · eval-loss tracking · GGUF/Ollama + Docker helpers ·
HF Hub push · structured-output training · RAG retrieval.

Planned items are aspirations, not promises — see [`docs/roadmap.md`](docs/roadmap.md).

---

## 🤝 Contributing

Contributions of all sizes are welcome. Read
[`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) first.

```text
git checkout -b feat/your-feature
# ... make changes + tests ...
ruff check . && mypy src/secforge && pytest -q
git commit -m "feat: ..."
git push -u origin feat/your-feature   # then open a PR against main
```

Bugs and ideas: [open an issue](https://github.com/kamalesh4044/secforge/issues).

---

## 📜 License

[MIT](LICENSE). The base model (Qwen2.5-Coder) is released by Alibaba under
its own [Apache-2.0 terms](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct);
check any dataset you use for its own license.

---

## 👨‍💻 Author

Built and maintained by [**kamalesh4044**](https://github.com/kamalesh4044).

## ⭐ Support

Star the repo, report issues, and contribute — it all helps a small project
get better. And once you train a model, share the adapter on the Hub.

---

<div align="center">

*SecForge — your model. Your data. Your terminal.*

</div>
