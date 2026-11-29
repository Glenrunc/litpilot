---
name: mutation-testing
description: Run mutation testing with mutmut to verify that tests actually catch bugs, then kill or justify every surviving mutant. Use after writing or changing tests or src/ code, before a release, or when asked whether the tests are any good.
---

# Mutation testing

Goal: prove the tests detect real bugs. mutmut makes small changes to `src/` (a "mutant",
e.g. `<` → `<=`, `+` → `-`, a constant changed) and runs the tests. If no test fails, the
mutant **survived**: a real bug of that shape would go unnoticed.

## 1. Pick the scope

- Changed code only (default, fast): find the modules touched in this task, e.g. with
  `git diff --name-only main -- src/`, and convert each path to a module glob:
  `src/sysrev_search/pricing.py` → `"sysrev_search.pricing*"`.
- Whole project (slow, before a release or if asked): no argument.

## 2. Run

```bash
rm -rf mutants                          # stale results otherwise
uv run mutmut run "<module glob>" ...   # or `uv run mutmut run` for everything
uv run mutmut results                   # lists surviving mutants only
```

If the run reports tests failing *before* mutation, stop: fix the test suite first.

## 3. Handle every surviving mutant

For each one:

```bash
uv run mutmut show <mutant-name>        # diff of the injected change
```

Then classify it:

1. **Missing test** (most cases): the mutated behaviour matters and no test checks it.
   Write a test that **fails on the mutant and passes on the real code**: assert the
   concrete value at the boundary or branch the mutant changed. Do not modify `src/` to
   kill a mutant.
2. **Weak assertion**: a test exercises the code but checks too little (e.g. `> 0`
   instead of `== 10.0`, `match="part"` on a message that matters). Strengthen the
   assertion.
3. **Equivalent mutant**: the change cannot alter observable behaviour (e.g. a log
   message, a default that is always overridden). Do not write a test for it. List it in
   the report with a one-line justification.

Never delete, skip or weaken existing tests to change the score.

## 4. Verify

Re-run the same scope (`rm -rf mutants && uv run mutmut run "<glob>"`), then
`uv run mutmut results`. Only the mutants classified as equivalent may remain.
Also run `uv run pytest` and `uv run python tools/check_test_quality.py`.

## 5. Report

```
Mutation testing: <scope>
Killed: X / Y (score Z%)
New/strengthened tests: <test names, one line each on what they now check>
Remaining survivors (equivalent): <mutant name> — <why it cannot change behaviour>
```

Be honest about the score. Do not call a survivor "equivalent" to avoid writing a test:
if you are unsure, treat it as a missing test.
