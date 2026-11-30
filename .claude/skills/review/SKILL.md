---
name: review
description: Review the current diff (uncommitted changes, a branch, or a PR) for bugs tests tend to miss before it lands. Use for "review my changes", "review this branch", "check my diff".
---

# Pre-landing review

Report-only by default. Do not edit files unless the user approves a fix.

The Stop hook already runs ruff, pyright, import-linter, `tools/check_test_quality.py`
and pytest. Do not repeat that work or report what those tools catch (style, types,
layer direction, assertion-free tests). Look for what they cannot see.

## 1. Scope the diff

- Base: the user's argument if given, else `main`.
- Collect `git diff main...HEAD`, plus `git diff` and `git diff --staged`.
- If the diff is empty, say so and stop.
- Read every changed file in full, not only the hunks.

## 2. Checklist pass

Only report what you can point to with a file and line.

**Correctness**
- Off-by-one, wrong comparison, inverted condition, unhandled `None` that types allow.
- Mutable default arguments; state shared across calls.
- Exceptions swallowed or caught too broadly in `src/`.
- Resources not closed; missing context managers.
- Async: blocking calls in coroutines, races on shared state.

**Trust boundaries**
- `subprocess` with `shell=True` or string-built commands; `eval`/`exec`;
  `pickle`/`torch.load` on untrusted files (`weights_only=True`).
- Path traversal from user input; SQL built by string formatting.
- Secrets, tokens or personal data in code, logs or committed files.

**Data and ML** (when the diff touches it)
- Leakage between train/val/test (fit before split, duplicates across splits).
- Metrics on the wrong split or with the wrong averaging; unseeded randomness in
  reported results.
- Silent shape/dtype/device mismatches; labels misaligned after shuffle or filter.

**Architecture** (what import-linter cannot see)
- I/O in `domain` or `services` without an import (`open()`, `os.environ`,
  `datetime.now()`, `random`) instead of an injected Protocol.
- Logic in `entrypoints` that belongs in a service.

**Gate edits** (always list these by name, even if justified)
- Raised thresholds, tolerances, timeouts or the coverage floor.
- New `noqa`, `type: ignore`, `test-quality: ignore`, or relaxed config
  (`pyproject.toml`, import-linter contracts, `.pre-commit-config.yaml`).
- Assertions loosened (exact value → `is not None`, `==` → `in`).
- Mocks that replace the behavior under test.

**Scope**
- Changes unrelated to the task (drive-by refactors, reformatting).
- New behavior in `src/` with no test covering it.
- Logic changes in `src/` with no mutation-testing run reported.

## 3. Adversarial pass

Dispatch one subagent with the Agent tool. Give it only the diff and the changed file
paths, not your findings, with this prompt:

> Think like an attacker and a chaos engineer. Find inputs, orderings, or environments
> that make this change fail or misbehave. Report only concrete failure scenarios with
> file:line, the input, and the wrong outcome. Say "none found" rather than speculate.

Merge its findings with yours. Drop anything you cannot confirm by reading the code.

## 4. Report

```
## Pre-landing review — main...HEAD (<N> files, +<a>/-<d>)

### Blocking
- [file:line] <bug>. Scenario: <input/state> → <wrong outcome>. Fix: <one line>.

### Should fix
- ...

### Gate edits
- <each item, or "none">

Verdict: SHIP | FIX FIRST
```

Empty sections say "none". Then ask which findings to fix.
