# litpilot

Reproducible literature reviews: query building, multi-source search, dedup, citation chasing, automated screening, data charting, PRISMA-S log.

## Commands

This project is managed by **uv**. Never call `pip`, `python` or tools directly.

- Install / sync: `uv sync`
- Add a dependency: `uv add <pkg>` (dev: `uv add --dev <pkg>`)
- Run code: `uv run python -m litpilot`
- Tests: `uv run pytest`
- Lint + format: `uv run ruff check --fix . && uv run ruff format .`
- Types: `uv run pyright`
- Architecture contracts: `uv run lint-imports`
- Test quality: `uv run python tools/check_test_quality.py`
- Mutation testing (slow): `uv run mutmut run && uv run mutmut results`
- Version: `uv version --short` / bump: `uv version --bump patch|minor|major`

Hooks enforce this automatically: ruff runs after each edit, and ruff + pyright +
import-linter + the test-quality checker + pytest run before you finish a turn. Fix what
they report. Never silence a rule (`noqa`, `type: ignore`, per-file ignores, config
change): redesign the code instead (e.g. split a function that has too many arguments).
The accepted exceptions, and the only ones:
- `S311` in `domain/screening.py`: seeded, reproducible sampling, not cryptography.
- `S101` in `tests/`: `assert` is how pytest checks a result.
- `S603` and `S607` in `.claude/hooks/`: the hooks run trusted local executables
  (`uv`, `git`) through `subprocess`.

## Layout

- `src/litpilot/`: application code (src layout, typed: `py.typed`)
- `tests/`: pytest tests, mirroring the `src/` structure
- `tools/`: project tooling scripts (not shipped), including the recall benchmark
- `benchmarks/recall/`: recall benchmark data (gold standard, protocols) and dated
  results; see its README

### Saved reviews

The MCP server saves each review as `review.json` (`adapters/review_files.py`), with a
`format_version`. Older files must keep loading: a new field gets a default when it is
absent. Bump `FORMAT_VERSION` only for a change older code cannot read correctly; newer
versions are refused with a message rather than misread.

### Architecture layers

Enforced by import-linter (`[tool.importlinter]` in `pyproject.toml`). A layer may import
the layers below it, never above. Create a layer only when you have code for it.

| Layer | Package | Contains |
|---|---|---|
| entrypoints | `litpilot.entrypoints` | CLI, API routes, `main`: parse input, wire dependencies, call services. No logic. |
| adapters | `litpilot.adapters` | I/O implementations: DB, HTTP clients, files, external services. |
| services | `litpilot.services` | Use cases: orchestrate domain logic through Protocols (ports). |
| domain | `litpilot.domain` | Pure business logic, dataclasses, Protocols. No I/O, no frameworks. |

Small projects may keep everything in a few top-level modules; introduce layers when the
code needs them. Never change the contract to make a violation pass: fix the dependency.

## Design rules

- Type hints on every public function, method and attribute.
- Separate I/O (files, DB, network, CLI) from business logic. Business logic must be
  testable without mocks of the outside world.
- Business code never imports infrastructure code; depend on `typing.Protocol`s and
  inject implementations from the entry point.
- Prefer functions and dataclasses; use classes when there is state to hold.
  Composition over inheritance.
- No speculative abstraction: no interface, factory or base class without a second real
  implementation or a concrete testing need. When in doubt, choose the simpler design.
- Make the smallest change that fixes the issue, and nothing more: no drive-by
  refactors, no reformatting of untouched code, no handling for states that cannot happen.

## Testing rules

A test is only useful if it fails when the behaviour it covers is broken.

- Assert on **observable behaviour and concrete values** (return values, state, raised
  errors, outputs), not on implementation details or "it ran without crashing".
- Never write tests that cannot fail: no `assert True`, no `assert x == x`, no test without
  an assertion, no `try/except: pass`. `tools/check_test_quality.py` enforces this.
- Never compute the expected value with the code under test. Hard-code expected values or
  derive them independently.
- Mock only external boundaries (network, filesystem, clock, randomness). Never mock the
  unit under test, and never assert only that a mock was called when you can check a result.
- Cover edge cases and error paths, not only the happy path: empty input, boundaries,
  invalid input, exceptions.
- **Never modify, weaken, skip or delete a test to make it pass.** If a test is wrong, say
  so explicitly and explain why before changing it. `skip`/`xfail` require `reason=`.
- When you write a test for new code, check that it fails without the implementation (or
  with a deliberately broken one) before considering it valid.

Mutation testing verifies that tests actually catch bugs: it introduces small changes in
`src/` (e.g. `<` → `<=`) and checks that at least one test fails.

- Use the `mutation-testing` skill (`/mutation-testing`): it scopes the run to changed
  modules, then kills or justifies every surviving mutant.
- Manual: `uv run mutmut run "<package>.<module>*"`, `uv run mutmut results`,
  `uv run mutmut show <mutant-name>`. Surviving mutants = bugs the tests would miss.
- Coverage floor: 80% branch coverage (`uv run pytest --cov`). Coverage says what ran,
  not what was checked; mutation score is the real signal.

## Safety

A PreToolUse hook (`.claude/hooks/guard_bash.py`) blocks catastrophic shell commands
and asks for confirmation on risky ones (`git reset --hard`, `rm -r`, force-push,
destructive SQL). If it blocks a command, do not work around it: explain what you
wanted to do and let the user decide.

## Commits and releases

- `master` is protected: work on a branch and open a pull request. Merging needs the
  CI (`quality`, `security`) green and an approved review from the code owner
  (`.github/CODEOWNERS`). Never push to `master` directly.
- One logical change per commit; never bundle unrelated changes.
- Commit messages follow **Conventional Commits** (enforced by a commit-msg hook):
  `feat: ...`, `fix: ...`, `docs: ...`, `refactor: ...`, `test: ...`, `chore: ...`,
  `ci: ...`; `feat!:` or a `BREAKING CHANGE:` footer for breaking changes.
- The version lives **only** in `pyproject.toml`. Never hard-code it elsewhere; read it
  with `importlib.metadata.version`.
- Release (only when the user asks):
  1. `uv version --bump patch|minor|major` (semantic versioning)
  2. `git commit -am "chore: release vX.Y.Z"`
  3. `git tag vX.Y.Z && git push && git push --tags`
  The `Release` workflow checks that the tag matches the version, runs all checks, builds
  the package and publishes a GitHub Release with generated notes.

## Definition of done

- New behaviour has tests; bug fixes start with a failing test.
- All hooks/checks pass.
- Run `/review` before opening a pull request.
- When a task adds or changes logic in `src/`, run the `mutation-testing` skill on the
  modules you touched and report the mutation score. Skip it only for pure refactors,
  docs or config changes, and say so.
- Summary states what changed, any design trade-off, and any rule you deliberately broke.
