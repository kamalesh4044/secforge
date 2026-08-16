# Training

SecForge fine-tunes an open-weight model with **QLoRA** (4-bit quantized base
+ low-rank adapters), which is what makes it possible on consumer hardware.

## What QLoRA does

- The base model is loaded in **4-bit (NF4)** and kept frozen — a 1.5B model
  uses only ~1 GB for weights.
- Small trainable **LoRA adapters** (typically ~1% of parameters) are attached
  to the attention and MLP projections (`q_proj`, `k_proj`, `v_proj`,
  `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- Training updates only the adapters; afterwards you **merge** them back into
  the base for a single deployable model.

Because the base already knows language and code, a few thousand examples are
enough to teach it your security-focused style and format.

## Defaults and where they come from

| Setting | Default | Why |
| --- | --- | --- |
| Model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | Small enough for a 4 GB GPU, strong coder |
| LoRA rank `r` | 16 | Good capacity for domain adaptation |
| LoRA alpha | 32 | Standard 2× scale of `r` |
| Sequence length | 2048 | Code + context fits comfortably |
| Epochs | 2 | Avoid overfitting small datasets |
| Batch × grad-acc | 1 × 4 | Effective batch 4 on small VRAM |
| Learning rate | `2e-4` | Typical for LoRA |
| fp16 | on (CUDA) | Keeps memory low on T4/RTX |
| Gradient checkpointing | on | Saves activation memory at a speed cost |

All are overridable via flags or `SECFORGE_*` env vars.

## Hardware guidance

| Setup | Recommended model | Notes |
| --- | --- | --- |
| RTX 2050 / 4 GB VRAM | **1.5B** (`Qwen2.5-Coder-1.5B-Instruct`) | Default config; reduce `--max-seq` to 1024 if you hit OOM |
| 8–16 GB (RTX 3060/4060, T4) | **3B** | `--model Qwen/Qwen2.5-Coder-3B-Instruct` |
| 16–24 GB | **7B** | `--model Qwen/Qwen2.5-Coder-7B-Instruct`, batch 2 |
| No GPU | — | Use [Colab](../colab/train.ipynb) (free T4) |
| CPU only (smoke) | SmolLM2-135M | `--no-4bit --dtype fp32 --max-steps 2` |

Rule of thumb: QLoRA on a ~3B model takes **under an hour** on a T4 for a few
thousand examples; a 7B fits on ~8 GB VRAM with these settings.

## Running training

```bash
secforge train \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --max-seq 2048 \
  --epochs 2 \
  --batch 1 --grad-acc 4 \
  --lr 2e-4 \
  --out models/secforge-adapter
```

The trainer:

1. Loads the base in 4-bit (skips quantization with `--no-4bit`, needed for CPU).
2. Attaches LoRA and prints the trainable-parameter ratio.
3. Tokenizes examples using the model's chat template with response-only loss.
4. Trains, evaluating on `valid.jsonl` every `--eval-steps` steps.
5. Saves the adapter (`adapter_config.json` + weights) and tokenizer to `--out`.

### Diagnosing

- **Loss** — training loss dropping toward ~0.5–1.0 is normal for QLoRA; watch
  eval loss to catch overfitting.
- **OOM** — lower `--max-seq`, lower `--batch`, or switch to a smaller model.
- **Output gibberish** — usually a broken chat template or too-short training;
  verify with `secforge eval` and the base model as a baseline.

## Smoke test without a GPU

```bash
secforge train --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --max-seq 256 --max-steps 2 --batch 1 --grad-acc 1 \
  --no-4bit --dtype fp32 --out models/smoke-adapter
```

CI runs exactly this on CPU to validate the pipeline (see
`.github/workflows/train-smoke.yml`).

## Merging

```bash
secforge merge --adapter models/secforge-adapter --out models/secforge-merged
```

Merged output is a normal transformers model — ready for chat, eval, serving,
or GGUF conversion (see [deployment.md](deployment.md)).
