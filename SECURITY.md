# Security

SecForge is a fine-tuning and serving toolkit. It is designed for **learning,
CTF/lab scenarios, secure code review, and authorized security testing** — not
for attacking systems you do not own.

## Reporting a vulnerability

Found a security issue in SecForge itself? Please do **not** open a public
issue. Email the maintainers instead:

- Open a **private vulnerability report** via the GitHub Security tab
  (preferred), or
- Email the repository author with the subject `[SECFORGE-SEC] <summary>`.

Please include:

- A description of the issue and the impact.
- Steps to reproduce, or a minimal proof of concept.
- Affected versions and any suggested fix, if you have one.

## Scope

- Secrets handling (API keys, model weights access).
- Command injection or path traversal in any CLI argument or dataset path.
- Vulnerabilities in the serving layer (`secforge serve`).
- Anything that could cause remote code execution when processing untrusted
  datasets or model files.

## Responsible use

The models produced with this toolkit:

- Should be used only on systems you own or have explicit authorization to test.
- Must not be used to generate malware, evade defenses, or attack third
  parties.
- Are research/educational artifacts; their output is not a substitute for
  human review or professional security assessment.

## Policy

1. We aim to acknowledge reports within 3 business days.
2. We will work with you on a coordinated fix before disclosure.
3. Reports handled through the private channel are never blamed publicly.

Thanks for helping keep SecForge — and the ecosystem around it — safe.
