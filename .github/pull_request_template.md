## What does this PR do?

<!-- One or two sentences. What problem does it solve, or what does it add? -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Docs / examples
- [ ] Refactor / cleanup

## How was it tested?

<!-- Be specific: commands you ran and what you saw. The quality gate below should pass. -->

```bash
ruff check .
ruff format --check .
mypy src/secforge
pytest -q
```

## Checklist

- [ ] I read [CONTRIBUTING.md](../../CONTRIBUTING.md)
- [ ] Tests added/updated for the change
- [ ] `docs/` updated if behavior changed
- [ ] No large or binary files added

<!--
Reminder: SecForge is for learning, CTF/lab scenarios, secure code review, and
authorized security testing. PRs that push it toward attacking systems people
don't own, or toward malware, will not be accepted.
-->
