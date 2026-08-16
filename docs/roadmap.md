# Roadmap

SecForge is early (v0.1.0) and intentionally small. This is the plan, in order
of impact. Planned items are aspirations — issues and PRs move them faster.

## Now (v0.1.0)

- [x] QLoRA training pipeline (lazy imports, 4-bit, CPU smoke-testable)
- [x] Dataset pipeline: local files, HF hubs, CVEFixes CSV, dedupe, splits
- [x] Merge, eval (token-overlap metrics + refusal rate), chat
- [x] OpenAI-compatible server with SSE streaming
- [x] `secforge` meta-CLI, pytest suite, ruff, mypy, pre-commit
- [x] CI (lint/typecheck/test/data-smoke) + CPU train-smoke workflow
- [x] Colab notebook for free-T4 training

## Short term

- [ ] Interactive dataset browser (`secforge explore`) to curate before training
- [ ] Eval with eval-loss tracking during training and overfitting warnings
- [ ] GGUF conversion helper + `Modelfile` and `Dockerfile` in-repo
- [ ] Push adapter/merged model to the Hugging Face Hub (`secforge push`)
- [ ] Structured output training (JSON vulnerability findings) and parsing

## Later

- [ ] Embedding-based retrieval for codebase-aware Q&A (RAG)
- [ ] GRPO/DPO fine-tuning stage for refusal/scope behavior
- [ ] Multi-provider serving (vLLM backend option)
- [ ] Release pipeline: versioned adapters + model cards

## Non-goals

- Pretraining a foundation model from scratch (out of scope by design).
- Anything aimed at attacking systems people do not own.
