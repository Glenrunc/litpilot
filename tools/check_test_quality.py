#!/usr/bin/env python3
"""Static checks that catch tests which cannot fail.

Rules:
  T001  test function contains no assertion
  T002  assertion on a constant (`assert True`, `assert 1`, `assert "x"`)
  T003  tautological comparison (`assert x == x`)
  T004  skip / xfail without a reason
  T005  exception swallowed in a test (`except: pass`)

An assertion is: an `assert` statement, `pytest.raises/warns/fail` (call or `with`),
a call to any `assert*` method (e.g. `mock.assert_called_once_with`), or a call to a
helper function in the same file that itself asserts.

Escape hatch, reason required: `# test-quality: ignore[T001] <reason>` on the `def` line.
Usage: python tools/check_test_quality.py [paths...]   (default: tests/)
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ASSERTING_PYTEST_FUNCS = {"raises", "warns", "fail", "deprecated_call"}
IGNORE_RE = re.compile(r"#\s*test-quality:\s*ignore\[(T\d{3}(?:,\s*T\d{3})*)\]\s+\S")


@dataclass(frozen=True)
class Issue:
    path: Path
    line: int
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.code} {self.message}"


def call_name(node: ast.AST) -> str:
    """Last attribute or name of a call target: `a.b.assert_x()` -> 'assert_x'."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def is_pytest_attr(node: ast.AST, names: set[str]) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return (
        isinstance(target, ast.Attribute)
        and target.attr in names
        and isinstance(target.value, ast.Name)
        and target.value.id == "pytest"
    )


def contains_assertion(func: ast.AST, helpers: set[str]) -> bool:
    for node in ast.walk(func):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            name = call_name(node)
            if name.startswith("assert") or name in helpers:
                return True
            if is_pytest_attr(node, ASSERTING_PYTEST_FUNCS):
                return True
    return False


def has_reason(call: ast.Call) -> bool:
    return bool(call.args) or any(kw.arg == "reason" for kw in call.keywords)


Reporter = Callable[[ast.AST, str, str], None]


def check_file(path: Path) -> list[Issue]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines()
    issues: list[Issue] = []

    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    helpers = {
        f.name for f in funcs if not f.name.startswith("test") and contains_assertion(f, set())
    }

    for func in (f for f in funcs if f.name.startswith("test")):
        match = IGNORE_RE.search(lines[func.lineno - 1])
        ignored = set(re.split(r",\s*", match.group(1))) if match else set[str]()

        def report(node: ast.AST, code: str, message: str, ignored: set[str] = ignored) -> None:
            if code not in ignored:
                issues.append(Issue(path, getattr(node, "lineno", 0), code, message))

        check_test(func, helpers, report)
    return issues


def check_test(
    func: ast.FunctionDef | ast.AsyncFunctionDef, helpers: set[str], report: Reporter
) -> None:
    if not contains_assertion(func, helpers):
        report(func, "T001", f"`{func.name}` has no assertion: it can never fail")

    for deco in func.decorator_list:
        skip_mark = is_pytest_mark(deco, {"skip", "xfail"})
        if skip_mark and not (isinstance(deco, ast.Call) and has_reason(deco)):
            report(deco, "T004", f"skip/xfail on `{func.name}` without reason=")

    for node in ast.walk(func):
        if isinstance(node, ast.Assert):
            check_assert(node, report)
        elif isinstance(node, ast.Call) and is_pytest_attr(node, {"skip", "xfail"}):
            if not has_reason(node):
                report(node, "T004", "pytest.skip/xfail() without a reason")
        elif isinstance(node, ast.ExceptHandler) and all(
            isinstance(stmt, ast.Pass) for stmt in node.body
        ):
            report(node, "T005", "exception swallowed with `pass`: failures are hidden")


def is_pytest_mark(node: ast.AST, names: set[str]) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return (
        isinstance(target, ast.Attribute)
        and target.attr in names
        and isinstance(target.value, ast.Attribute)
        and target.value.attr == "mark"
    )


def check_assert(node: ast.Assert, report: Reporter) -> None:
    test = node.test
    if isinstance(test, ast.Constant) and test.value:
        report(node, "T002", f"`assert {test.value!r}` always passes")
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq | ast.Is | ast.GtE | ast.LtE)
        and ast.dump(test.left) == ast.dump(test.comparators[0])
    ):
        report(node, "T003", "both sides of the comparison are identical")


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv] or [Path("tests")]
    files = [p for r in roots for p in ([r] if r.is_file() else sorted(r.rglob("test_*.py")))]
    issues = [issue for f in files for issue in check_file(f)]
    for issue in issues:
        print(issue)
    if issues:
        print(f"\n{len(issues)} test-quality issue(s) in {len(files)} file(s).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
