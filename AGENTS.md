# Instructions for coding agents

Read [README.md](README.md) for what the platform does and how acceptance works. This file
lists what is easy to break. In this repo "agent" usually means a business agent in `agents/`.

## Commands

Setup: `uv sync --frozen`. Run all of these before you finish; CI runs the same checks.

```sh
uv run ruff check .
uv run ruff format --check .
uv run agents validate
uv run agents litellm-config --check
uv run pytest -q
```

Tests need no key or network. To try an agent for free, use the mock model:
`uv run agents exam refund-requests --set dev --model mock`. It misreads some cases on purpose,
so wrong answers and handovers there are expected.

## Ask the owner first

- **Real exams.** `agents exam` without `--model mock` calls a real model when a key is set and
  can use up the free daily limit.
- **Changes that void acceptance.** A passed exam is tied to a hash of the exact file contents,
  so even a comment or reformatting counts. `fingerprint()` in `agent_platform/loader.py` lists
  what is covered: agent code, holdout cases, most of the platform runtime, the sandbox, model
  and tool config, `pyproject.toml` and `uv.lock`. Keep unrelated cleanup out of those files,
  and say in your summary when a change requires a new exam.

## Never

- Open `agents/*/evals/holdout.jsonl` while working on prompts or rules, or copy its cases into
  dev. Build against `dev.jsonl`.
- Edit expected answers, `min_accuracy` or the bars in `config/platform.yaml` to make a check pass.
- Invent sign-offs, build decisions or staff observations in `proposal.yaml` or `readiness/`.
  People supply them, and agent code comes only after `agents readiness` clears the proposal.
- Commit `.env`, `reports/` or `var/`.

## Code rules

- The model only reads text. Amounts, dates, limits and policy decisions belong in plain code,
  as in `agents/refund-requests/policy.py`. When a case is unclear, hand it over to a person.
- Agents reach models through `agent_platform.gateway` and tools through `agent_platform.tools`.
  Don't call a provider or `sandbox` directly: that skips cost tracking and permissions.
- `graph.py` and `job.py` never write. A write is proposed by `build_action()` in `action.py`,
  and the platform executes it.
- `deploy/litellm.yaml` is generated. Edit `config/models.yaml`, then run
  `uv run agents litellm-config`.
- Tests run on temporary copies of folders and config (`tests/conftest.py`). Keep them offline.
