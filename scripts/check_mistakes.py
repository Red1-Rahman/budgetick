# scripts/check_mistakes.py
"""checks that stop mistakes we have already made from coming back.

every check has an id (M001, M002, ...), a reason, and a function that returns a list of
problems (an empty list means fine). this file is the log of our mistakes.

to add a check after a new mistake:
  1. write the cheapest check you can (a regex rule in _LINE_RULES, or a small function)
  2. give it the next free id and write why it exists
  3. prove it: make the mistake on purpose and see the check fail, undo it and see it pass
  4. never silence a failing check. fix the code. if the check itself is wrong, fix the check

stdlib only, so it runs anywhere. usage: python scripts/check_mistakes.py
"""

import ast
import csv
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SELF = "scripts/check_mistakes.py"
_COMMIT_RE = re.compile(r"^(feat|fix|docs|test|refactor|perf|build|ci|chore)(\([a-z0-9_]+\))?: \S")
_MAX_SUBJECT = 72
_WARNING_ONLY = frozenset({"M016"})
_SCOPES = frozenset(
    {"data", "kernels", "backends", "harness", "analysis", "reporting", "cli", "docs", "ci"}
)
_OPTIMAL_TOL_RE = re.compile(r"optimal_length.{0,200}?\babs\s*=\s*([0-9.eE+-]+)", re.DOTALL)
_PRIVATE = ("AGENTS.md", "CLAUDE.md", ".agents/", ".venv/", "temp/")
_RASTER = (".png", ".jpg", ".jpeg", ".gif", ".bmp")


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=_ROOT, capture_output=True, text=True, check=True)
    return [p for p in out.stdout.splitlines() if (_ROOT / p).is_file()]


def _lines(path: str) -> list[str]:
    return (_ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines()


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True)
    return out.stdout.splitlines() if out.returncode == 0 else []


# ---------- line rules: (id, why, regex, folders, file suffixes, message) ----------
_SRC = ("src/",)
_CODE = ("src/", "tests/", "scripts/", "configs/")
_LINE_RULES = [
    (
        "M004",
        "Any hides type errors",
        r"(import .*\bAny\b|:\s*Any\b|->\s*Any\b|\[Any\b|,\s*Any\b|typing\.Any\b)",
        _SRC,
        (".py",),
        "do not use Any, write the real type",
    ),
    (
        "M005",
        "type: ignore without a reason hides real bugs",
        r"#\s*type:\s*ignore[^#]*$",
        _SRC,
        (".py",),
        "a type: ignore needs a reason: '# type: ignore[code]  # why'",
    ),
    (
        "M006",
        "bare except swallows every error",
        r"^\s*except\s*:",
        _SRC,
        (".py",),
        "catch a specific exception",
    ),
    (
        "M007",
        "library code must not print",
        r"^\s*print\(",
        _SRC,
        (".py",),
        "return the value or raise, do not print",
    ),
    (
        "M008",
        "global numpy random state is not reproducible",
        r"\bnp\.random\.(?!default_rng\b)",
        _SRC + ("tests/",),
        (".py",),
        "use np.random.default_rng(seed) with a recorded seed",
    ),
    (
        "M009",
        "wrong clock for timing",
        r"\btime\.time\(|\btime\.perf_counter\(",
        _SRC,
        (".py",),
        "use time.perf_counter_ns()",
    ),
    (
        "M010",
        "process start method must be spawn on every os",
        r"\bmultiprocessing\.(Pool|Process)\(|get_context\(\s*['\"]fork|set_start_method\(",
        _SRC,
        (".py",),
        "use multiprocessing.get_context('spawn')",
    ),
    (
        "M011",
        "tests must not depend on timing",
        r"\btime\.(time|perf_counter|perf_counter_ns|sleep)\(",
        ("tests/",),
        (".py",),
        "tests check correctness only, never timing",
    ),
    (
        "M012",
        "absolute paths break on other machines",
        r"\b[A-Za-z]:\\|/home/|/Users/",
        _CODE,
        (".py", ".yaml", ".yml"),
        "build paths from the project root with pathlib",
    ),
]


def _check_line_rules() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {rule[0]: [] for rule in _LINE_RULES}
    for path in _tracked():
        if path == _SELF:
            continue
        for rule_id, _why, pattern, folders, suffixes, message in _LINE_RULES:
            if not path.startswith(folders) or not path.endswith(suffixes):
                continue
            for number, line in enumerate(_lines(path), start=1):
                if re.search(pattern, line):
                    found[rule_id].append(f"{path}:{number}: {message}")
    return found


# ---------- other checks ----------
def _check_private_files() -> list[str]:
    return [
        f"{p}: private or ignored file is tracked, run: git rm --cached {p}"
        for p in _tracked()
        if p.startswith(_PRIVATE) or p.endswith((".zip", ".pyc"))
    ]


def _stem_case_ok(name: str) -> bool:
    letters = [c for c in name.split(".")[0] if c.isalpha()]
    return all(c.islower() for c in letters) or all(c.isupper() for c in letters)


def _check_file_names() -> list[str]:
    problems = []
    for path in _tracked():
        for part in (p for p in path.split("/") if not p.startswith(".")):
            if not _stem_case_ok(part):
                problems.append(f"{path}: '{part}' mixes upper and lower case, use one case")
        stem = path.split("/")[-1].split(".")[0]
        if "-" in stem and not path.startswith("data/"):
            problems.append(f"{path}: use underscores, not hyphens, in file names")
    return problems


def _check_raster_images() -> list[str]:
    return [
        f"{p}: use a vector file (svg or pdf), not a raster image"
        for p in _tracked()
        if p.lower().endswith(_RASTER) and not p.startswith("data/")
    ]


def _parse(path: str) -> ast.AST | None:
    try:
        return ast.parse((_ROOT / path).read_text(encoding="utf-8"), filename=path)
    except SyntaxError:
        return None


def _check_array_dtype() -> list[str]:
    needs = {"zeros": 2, "ones": 2, "empty": 2, "full": 3}  # positional count that includes dtype
    problems = []
    for path in [p for p in _tracked() if p.startswith("src/") and p.endswith(".py")]:
        for node in ast.walk(_parse(path) or ast.Module(body=[], type_ignores=[])):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            if (
                isinstance(owner, ast.Name)
                and owner.id in ("np", "numpy")
                and node.func.attr in needs
            ):
                has_dtype = (
                    any(k.arg == "dtype" for k in node.keywords)
                    or len(node.args) >= needs[node.func.attr]
                )
                if not has_dtype:
                    problems.append(
                        f"{path}:{node.lineno}: np.{node.func.attr}(...) needs an explicit dtype"
                    )
    return problems


def _check_mutable_defaults() -> list[str]:
    problems = []
    for path in [p for p in _tracked() if p.startswith(("src/", "tests/")) and p.endswith(".py")]:
        for node in ast.walk(_parse(path) or ast.Module(body=[], type_ignores=[])):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
                if any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in defaults):
                    problems.append(
                        f"{path}:{node.lineno}: mutable default argument in {node.name}()"
                    )
    return problems


def _check_data_manifest() -> list[str]:
    files = {p for p in _tracked() if p.startswith(("data/maps/", "data/scenarios/"))}
    if not files:
        return []
    problems = []
    manifest = _ROOT / "data" / "manifest.csv"
    if not manifest.is_file():
        return ["data/manifest.csv: missing while data files are tracked"]
    listed = set()
    with open(manifest, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            folder = "maps" if row["kind"] == "map" else "scenarios"
            listed.add(f"data/{folder}/{row['family']}/{row['local_name']}")
    problems += [
        f"{p}: tracked but not listed in data/manifest.csv" for p in sorted(files - listed)
    ]
    problems += [
        f"{p}: listed in data/manifest.csv but not tracked" for p in sorted(listed - files)
    ]
    readme = _ROOT / "data" / "readme.md"
    text = readme.read_text(encoding="utf-8").lower() if readme.is_file() else ""
    if "sturtevant" not in text or "moving ai" not in text:
        problems.append(
            "data/readme.md: must credit the Moving AI Lab and Sturtevant while data is tracked"
        )
    return problems


def _commit_subjects() -> list[str]:
    base = os.environ.get("BASE_SHA", "").strip()
    if base and set(base) != {"0"} and _git("cat-file", "-t", base):
        return _git("log", "--no-merges", "--format=%s", f"{base}..HEAD")
    return _git("log", "-1", "--no-merges", "--format=%s")


def _check_commit_messages() -> list[str]:
    problems = []
    for subject in _commit_subjects():
        if not _COMMIT_RE.match(subject):
            problems.append(f"commit '{subject}': use 'type(scope): subject'")
        elif len(subject) > _MAX_SUBJECT or subject.endswith("."):
            problems.append(
                f"commit '{subject}': at most {_MAX_SUBJECT} characters and no trailing full stop"
            )
    return problems


def _check_commit_scopes() -> list[str]:
    problems = []
    for subject in _commit_subjects():
        match = _COMMIT_RE.match(subject)
        if not match:
            continue
        scope = match.group(2)
        if scope is None:
            continue
        name = scope[1:-1]
        if name not in _SCOPES:
            problems.append(
                f"commit '{subject}': scope '{name}' is not in docs/conventions.md; "
                f"use one of {', '.join(sorted(_SCOPES))}"
            )
    return problems


def _check_influence_blocked_regression() -> list[str]:
    source = _ROOT / "src" / "budgetick" / "influence_map.py"
    if not source.is_file():
        return []
    test_path = "tests/test_influence_map.py"
    test_file = _ROOT / test_path
    if not test_file.is_file():
        return [f"{test_path}: missing; keep the blocked-source regression test"]
    if "def test_blocked_source_does_not_leak(" not in test_file.read_text(encoding="utf-8"):
        return [
            f"{test_path}: keep test_blocked_source_does_not_leak; "
            "it catches influence leaking out of walls"
        ]
    return []


def _check_scenario_tolerance() -> list[str]:
    problems = []
    for path in _tracked():
        if not path.startswith("tests/") or not path.endswith(".py"):
            continue
        text = (_ROOT / path).read_text(encoding="utf-8")
        for match in _OPTIMAL_TOL_RE.finditer(text):
            try:
                tolerance = float(match.group(1))
            except ValueError:
                continue
            if tolerance < 1e-4:
                line = text.count("\n", 0, match.start()) + 1
                problems.append(
                    f"{path}:{line}: scenario lengths use a rounded sqrt(2); "
                    "compare with abs=1e-4 or looser"
                )
    return problems


def _check_process_main_guard() -> list[str]:
    """Entry scripts that start worker processes need a __main__ guard.

    spawn re-runs the main module inside every child, so without the guard each
    child starts its own pool of children and the run cascades until it hangs.
    """
    starts_processes = ("utility_processes_", "multiprocessing")
    guarded = ('if __name__ == "__main__"', "if __name__ == '__main__'")
    problems = []
    for path in _tracked():
        if not path.startswith("scripts/") or not path.endswith(".py") or path == _SELF:
            continue
        text = (_ROOT / path).read_text(encoding="utf-8")
        if any(token in text for token in starts_processes) and not any(
            guard in text for guard in guarded
        ):
            problems.append(
                f"{path}: starts worker processes but has no if __name__ == "
                '"__main__" guard; spawn re-runs the script in every child'
            )
    return problems


_CHECKS: list[tuple[str, str, Callable[[], list[str]]]] = [
    ("M001", "private files and downloads must never be committed", _check_private_files),
    ("M002", "one case per name, underscores not hyphens (naming rule)", _check_file_names),
    ("M003", "figures must be vector files (course checklist)", _check_raster_images),
    ("M013", "numpy arrays need an explicit dtype (memory and type safety)", _check_array_dtype),
    ("M014", "mutable default arguments share state between calls", _check_mutable_defaults),
    ("M015", "tracked data must match the manifest and keep its attribution", _check_data_manifest),
    ("M016", "commit messages follow type(scope): subject", _check_commit_messages),
    ("M017", "commit scopes must match docs/conventions.md", _check_commit_scopes),
    (
        "M018",
        "influence blocked-source regression test must stay",
        _check_influence_blocked_regression,
    ),
    (
        "M019",
        "scenario lengths are rounded, so test tolerances must be loose",
        _check_scenario_tolerance,
    ),
    (
        "M020",
        "entry scripts that start worker processes need a __main__ guard",
        _check_process_main_guard,
    ),
]


def main() -> int:
    results: list[tuple[str, str, list[str]]] = []
    line_found = _check_line_rules()
    for rule_id, why, *_rest in _LINE_RULES:
        results.append((rule_id, why, line_found[rule_id]))
    results += [(i, why, fn()) for i, why, fn in _CHECKS]
    failed = 0
    passed = 0
    warnings = 0
    for rule_id, why, problems in sorted(results):
        if problems and rule_id in _WARNING_ONLY:
            status = "WARN"
            warnings += 1
        elif problems:
            status = "FAIL"
            failed += 1
        else:
            status = "ok  "
            passed += 1
        print(f"{status} {rule_id} {why}")
        for problem in problems:
            print(f"       {problem}")
    summary = f"\n{passed} of {len(results)} checks passed"
    if warnings:
        summary += f"; {warnings} warning-only check(s)"
    print(summary)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
