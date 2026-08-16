# Data

Fine-tuning quality is data quality. A few thousand **clean, well-curated**
examples beat tens of thousands of noisy ones for QLoRA on small models.

## Canonical format

Every example is normalized to one JSONL line:

```json
{
  "system": "You are SecForge, a security-focused coding assistant...",
  "user": "Review this code for SQL injection.\n\n## Code\n```python\n...```",
  "assistant": "## Vulnerability\n...",
  "source": "local:my-data.jsonl"
}
```

`secforge prepare` accepts many input shapes and converts them:

| Input shape | Detected via |
| --- | --- |
| `messages` / `conversations` (ChatML) | roles `user`/`assistant` (or `human`/`gpt`) |
| `instruction` + `input` + `output` | instruction-style |
| `prompt` + `completion` / `response` | prompt-completion |
| CVEFixes-style CSV | `before_change` / `after_change` columns |
| canonical `system`/`user`/`assistant` | as-is |

Rows without usable `user` + `assistant` text, outside `20–12,000` chars, or
duplicates are dropped (counts are printed).

## Adding local data

```bash
secforge prepare \
  --local data/raw/my-examples.jsonl \
  --local data/raw/cvefixes.csv \
  --out data/processed
```

The seed file at `data/raw/seed_examples.jsonl` runs offline for smoke tests.

## Hugging Face sources

```bash
secforge prepare --hub bigcode/self-oss-instruct-sc2-exec-filter-50k:2000
```

`--hub ID:LIMIT` loads `ID` (train split) and converts rows. Good starting
points for security + coding fine-tunes:

| Source | Why it helps |
| --- | --- |
| [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | Diverse coding instructions (needs a Hugging Face token for this one) |
| [deepmind/code_contests](https://huggingface.co/datasets/deepmind/code_contests) | Competitive programming problems with solutions |
| [TikiTribe/claude-secure-coding-rules](https://github.com/TikiTribe/claude-secure-coding-rules) | Community security-rule corpus (clone + point `--local` at the JSON) |
| **CVEFixes v1.0.8** | Real vulnerable→fixed function pairs from public CVEs. Download the CSV from [Zenodo](https://zenodo.org/records/10975439) and pass it with `--local`; rows become security-review examples. |

## Recommended recipe

1. Seed + ~1–2k curated security Q&A (CTF writeups you wrote, OWASP guides you
   paraphrased, code-review pairs).
2. A slice of coding instructions (e.g. 1–2k from self-oss) to keep general
   coding ability.
3. Mix sources, cap totals, shuffle, and inspect `data/processed/` before training.

## Hygiene rules

- Only public, legally-usable sources. No scraping private/leaked data.
- Balance: include vulnerable *and* clean examples, and answer-style *and*
  code-style rows.
- Keep the `system` prompt consistent (SecForge's by default) so training
  doesn't fight different personalities.
- Watch `avg assistant chars` in the report; very long answers inflate token
  usage and may get dropped by `--max-seq`.
