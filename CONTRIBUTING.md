# Contributing

Thanks for helping grow SecForge. This is a community project that turns an
open-weight model into a useful, local, security-focused coding assistant.

## Code of conduct

Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Be respectful and constructive.

## Project scope

SecForge is for **learning, CTF/lab scenarios, secure code review, and
authorized security testing**. Contributions that push it toward attacking
systems people do not own, or toward malware, will not be accepted.

## Getting set up

```bash
git clone https://github.com/kamalesh4044/secforge.git
cd secforge

# Create a virtual environment
python -m venv .venv
# activate it (Windows: .venv\Scripts\activate, macOS/Linux: source .venv/bin/activate)

# Install the package with train + dev extras
pip install -e ".[train,dev]"

# Install git hooks
pre-commit install
```

## Development workflow

1. **Branch off `main`**: `git checkout -b feat/your-feature`.
2. **Make changes.** Follow the existing structure: heavy imports (torch,
   transformers, peft) are lazy — keep them inside functions. Keep pure logic
   importable without a GPU stack.
3. **Write tests.** Unit tests live in `tests/` and must not require a GPU or
   network. Mark anything that does with `@pytest.mark.gpu` /
   `@pytest.mark.network` (they are deselected by default).
4. **Verify everything**:

   ```bash
   ruff check .
   ruff format --check .
   mypy src/secforge
   pytest -q
   python -m secforge prepare --local data/raw/seed_examples.jsonl --out data/processed
   ```

5. **Commit** with a clear message. Conventional style is appreciated
   (`feat:`, `fix:`, `docs:`, `test:`...). This project's own `secforge` model
   can even suggest a message once trained 😉
6. **Push** and open a **pull request** against `main`.

## CI

GitHub Actions runs lint, type checks, and tests on every push/PR, plus an
optional CPU train smoke test. Make sure your branch passes before requesting
review.

## Documentation

- Keep `docs/` in sync with behavior changes.
- The `README.md` must stay accurate: no invented benchmarks or screenshots.
- New datasets deserve a mention in `docs/data.md`.

## Dataset hygiene

- Prefer public, legally-usable sources (see `docs/data.md`).
- No scraping or redistribution of private/leaked data.
- Never commit large binary data to the repo — data lives in `data/` which is
  gitignored, or on the Hugging Face Hub.

## Maintainers

- [kamalesh4044](https://github.com/kamalesh4044)

Questions? Open an issue with the `question` label.
