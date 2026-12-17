# Contributing to Minerva

Thanks for helping. Priorities, in order: **correctness, simplicity, maintainability, features**.
Small, reviewable pull requests with tests are preferred over large ones.

## Setup

For development without Docker, use Python 3.13, [uv](https://docs.astral.sh/uv/), Node 24 LTS (24.15 or later) and pnpm 12. From the repository root, install the dependencies and start the API with a local SQLite database.

```sh
uv sync
pnpm install
cd services/api
export MINERVA_DATABASE_URL=sqlite+pysqlite:///./dev.sqlite
uv run alembic upgrade head
uv run uvicorn minerva_api.main:app_from_env --factory --port 8100
```

In a second terminal at the repository root, run `pnpm --filter @minerva/web dev`.
Open the [workspace](http://localhost:3000) or the [interactive API docs](http://localhost:8100/docs).
For PostgreSQL integration tests, set `MINERVA_TEST_DATABASE_URL` to a dedicated test database and run `uv run pytest services`.

## Before you open a pull request

Follow the [README review rule](AGENTS.md#keep-the-readme-current) for every change. Update affected
sections in the same pull request or explain why the current README still applies.

`make check` runs everything below (and `make help` lists the other shortcuts). `uvx pre-commit install`
adds optional git hooks (ruff, prettier, gitleaks).

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy packages/engine/src packages/knowledge/src services/api/src
uv run pytest
uv run python -m minerva_knowledge verify
uv run python scripts/check_agent_files.py
pnpm lint && pnpm typecheck && pnpm test
```

## Mathematical changes

- Every operation must produce real results from a real engine, or return an explicit status
  (`unchanged`, `not_verified`, `unsupported`, ...). Never add a plausible-looking fallback.
- Add regression tests with expected values, negative cases (things that must **not** simplify) and
  assumption cases (the result changes with `positive`, `real`, ...).
- Do not use `eval`, `exec`, `sympify` or `parse_expr` on user input.

## Requesting a feature

Use [Feature request](https://github.com/OscarJHernandez/minerva/issues/new/choose) in GitHub
Issues for new capabilities and usability improvements. Search existing issues first to avoid
duplicates. Describe the problem, proposed user experience, a concrete mathematical example
where applicable, and observable acceptance criteria. A feature request is a proposal, not a
commitment to implement it.

Maintainers can triage requests with the `enhancement` label, area labels, milestones, and
GitHub Projects as the backlog grows. Link implementation pull requests to their feature issue.
Use the existing bug and incorrect-result forms for regressions and mathematical errors.

## Adding a handbook entry

1. Choose or add a chapter in `packages/knowledge/src/minerva_knowledge/data/chapters.yaml`.
2. Add the entry to a YAML file in `data/entries/`. Required: `id` (unique, dotted), `title`, `kind`,
   `chapter`, `verification`. Then one of:
   - `rule` (pattern variables and `conditions`) for identities the engine may apply;
   - `check` (`derivative`, `antiderivative`, `integral`, `series`, `tensor`, `equation`) with `statement_latex`;
   - `verification: stated` with `statement_latex` for literature records that cannot be checked.
3. State validity conditions explicitly (`conditions`, `validity`). If a rule needs `x > 0`, say so.
4. Run `uv run python -m minerva_knowledge verify`. Entries labelled `symbolic` must have a symbolic zero.
5. **Sources and copyright:** write formulas yourself and cite by locator (`DLMF §4.21`). Do not paste
   text, tables or figures from books or papers unless the licence allows it and you note it in
   `provenance`. Mathematical facts are not copyrightable; a publisher's selection and wording are.
6. Avoid `E`, `I`, `pi`, `oo` as variable names in text syntax (they are constants).

## Dependencies

Prefer small, permissively licensed (MIT/BSD/Apache) libraries. No GPL/AGPL runtime dependencies without
a licence discussion first (see `docs/licensing.md`). Explain why a new dependency is needed.

## Security

Never include secrets, personal data or infrastructure details in issues, commits or logs. Report
vulnerabilities privately (see SECURITY.md).

## Working with coding agents

Agent rules live in `AGENTS.md` (Claude Code reads it through `CLAUDE.md`), with task-specific skills in
`.agents/skills/`. Agents follow the same rules as people: nothing is pushed or opened as a pull request
without a human's instruction, and agent-authored pull requests say so at the top and start as drafts.
See `docs/agentic-development.md`.

## Conduct

Be respectful; see CODE_OF_CONDUCT.md.
