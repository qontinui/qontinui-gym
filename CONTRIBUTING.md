# Contributing

Thanks for your interest in contributing to qontinui. This document explains how to submit changes and what you're agreeing to when you do.

**Outside pull requests are not accepted at present.** Every change to this repository comes from a branch of this repository, pushed by the maintainer or the maintainer's automation, and a pull request from a fork will not be merged. The terms and steps below are the ones that apply if outside contributions open.

## License: AGPL-3.0-or-later

This project is licensed under the **GNU Affero General Public License v3 or later** (`AGPL-3.0-or-later`). The full text is in [`LICENSE`](LICENSE).

What this means for you as a contributor:

- Anyone can use, modify, and redistribute the code under the same AGPL terms.
- If you (or anyone else) runs a modified version of qontinui as a network service, the AGPL requires you to publish your modifications under AGPL too — this is the "network copyleft" provision and the reason this project chose AGPL.
- For typical self-hosting, internal use, forking, or contributing back, AGPL is no different from GPL in practice.

If your employer has policies about contributing to AGPL projects, please confirm with them before you submit a PR.

## Contributor License Agreement (CLA)

All non-trivial contributions require signing the qontinui CLA before they can be merged. The CLA grants Joshua Spinak (the project author) the right to relicense your contribution under any future license — this is the standard open-core pattern (Apache, Google, MongoDB, GitLab all use a similar CLA) and exists so the project can adapt its license posture in the future without re-litigating contributor consent.

The CLA does **not** transfer copyright. You retain copyright in your contributions; you grant a relicensing right.

**How to sign:** follow [`CLA.md`](CLA.md) §7 — a pull request that adds your name and the date to a `CONTRIBUTORS` file. There is no CLA bot. A signature applies across all qontinui repositories.

Trivial changes (typo fixes, single-line documentation tweaks) do not require a CLA, at the maintainer's discretion.

## Code style

This repository follows these conventions:

- Edit existing files in preference to creating new ones; keep changes scoped to the task.
- No comments unless the *why* is non-obvious. Don't narrate what well-named code already says.
- No backwards-compatibility shims unless explicitly requested.
- Lint with `ruff check .`, type-check with `mypy src` (strict; `[tool.mypy] strict = true`) and test with `pytest`. Ruff and mypy are configured in `pyproject.toml`, and all three are Poetry dev dependencies, so run them through `poetry run` after `poetry install --with dev --all-extras`. No formatter is configured: nothing runs `ruff format` or any other formatter on this repository.
- The `qontinui CI` workflow (`.github/workflows/qontinui-ci.yml`) runs on every pull request: its `test` job runs `poetry check --lock` and `poetry run pytest`, and its `lint` job runs `poetry run ruff check .` and `poetry run mypy src`. `poetry run pre-commit run --all-files` runs ruff (with `--fix`, pinned to the same version as the locked dev dependency) and generic file checks, but not mypy or the tests.

## Submitting a change

1. Fork the repository and create a feature branch.
2. Make your change. Add tests where appropriate.
3. Run the local checks (lint, type-check, tests) — the Code style section above names the commands.
4. Open a pull request against `main`. Describe the *why* in the PR body, not the *what* — the diff already shows the *what*.
5. Sign the CLA as [`CLA.md`](CLA.md) §7 describes, if you have not signed it already.
6. A maintainer will review. Expect feedback; we keep the bar high because every change becomes part of the shipped product.

## Reporting bugs / requesting features

Open a GitHub issue. For security vulnerabilities, please email the maintainers directly rather than filing a public issue.

## Code of conduct

Be kind. Be specific. No harassment. Discussions stay on the technical merits.
