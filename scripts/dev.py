# scripts/dev.py
"""development tasks for budgetick.

stdlib only, so it runs before any dependency is installed, on windows, linux and macos.

usage:
    python scripts/dev.py <task> [options]

tasks:
    setup    create .venv and install the package with dev tools
    check    print environment and hardware facts
    test     run pytest (extra arguments are passed through)
    safetest run pytest with numba bounds checking on
    mistakes run scripts/check_mistakes.py (rules learned from past mistakes)
    lint     run ruff and mypy (strict)
    data     rebuild data/ from the zips in temp/
    freeze   write a requirements-lock file for this operating system
    clean    remove caches and build output
    exec     run any command inside the venv, for example:
             python scripts/dev.py exec -- python -c "print(1)"
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_VENV = _ROOT / ".venv"
_CACHE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
_BUILD_DIRS = {"build", "dist"}

_PROBE = """
import importlib, os
for name in ("numpy", "numba", "scipy", "pandas", "psutil", "matplotlib"):
    try:
        module = importlib.import_module(name)
        print(f"  {name}: {module.__version__}")
    except Exception as error:
        print(f"  {name}: not available ({type(error).__name__})")
try:
    import psutil
    print(f"  cpu cores: {psutil.cpu_count(logical=False)} physical, "
          f"{psutil.cpu_count(logical=True)} logical")
    print(f"  memory: {psutil.virtual_memory().total / 2**30:.1f} GiB")
except Exception:
    print(f"  cpu cores: {os.cpu_count()} logical")
try:
    import numba
    print(f"  numba threading layer config: {numba.config.THREADING_LAYER}")
    print(f"  numba threads: {numba.config.NUMBA_NUM_THREADS}")
except Exception:
    pass
"""


def _venv_python():
    return _VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _venv_tool(name):
    suffix = ".exe" if os.name == "nt" else ""
    folder = "Scripts" if os.name == "nt" else "bin"
    return _VENV / folder / (name + suffix)


def _run(command, check=True, env=None):
    parts = [str(part) for part in command]
    print("+ " + " ".join(parts), flush=True)
    result = subprocess.run(parts, cwd=_ROOT, env=env)
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result.returncode


def _require_venv():
    if not _venv_python().exists():
        raise SystemExit("no .venv found. run: python scripts/dev.py setup")
    return _venv_python()


def _power_info():
    try:
        if os.name == "nt":
            out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
            return out.stdout.strip() or "unknown"
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        if governor.exists():
            return "cpu governor: " + governor.read_text().strip()
    except OSError:
        pass
    return "unknown"


def _task_setup(args):
    if sys.version_info < (3, 11) and not args.python:
        raise SystemExit(
            "python 3.11 or newer is required (use --python to pick another interpreter)"
        )
    base = args.python or sys.executable
    if not _venv_python().exists():
        _run([base, "-m", "venv", _VENV])
    python = _venv_python()
    _run([python, "-m", "pip", "install", "--upgrade", "pip"])
    target = f".[{args.extras}]" if args.extras else "."
    _run([python, "-m", "pip", "install", "-e", target])
    print("setup done. try: python scripts/dev.py check")


def _task_check(args):
    print(f"os: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"python running this script: {platform.python_version()}")
    print(f"power: {_power_info()}")
    gpu = "found" if shutil.which("nvidia-smi") else "not found (gpu work needs an nvidia gpu)"
    print(f"nvidia-smi: {gpu}")
    if _venv_python().exists():
        print(f"venv: {_VENV}")
        _run([_venv_python(), "-c", _PROBE], check=False)
    else:
        print("venv: missing (run: python scripts/dev.py setup)")


def _task_test(args):
    _run([_require_venv(), "-m", "pytest", *args.rest])


def _task_mistakes(args):
    _run([sys.executable, _ROOT / "scripts" / "check_mistakes.py"])


def _task_safetest(args):
    # same tests with numba bounds checking on, so a bad array index raises IndexError
    # instead of silently touching other memory. never use this mode for timings.
    env = dict(os.environ, NUMBA_BOUNDSCHECK="1")
    _run([_require_venv(), "-m", "pytest", *args.rest], env=env)


def _task_lint(args):
    python = _require_venv()
    _run([python, "-m", "ruff", "check", "."])
    _run([python, "-m", "ruff", "format", "--check", "."])
    _run([python, "-m", "mypy"])
    _run([_venv_tool("lint-imports")])


def _task_data(args):
    _run([sys.executable, _ROOT / "scripts" / "setup_data.py"])


def _task_freeze(args):
    python = _require_venv()
    out = subprocess.run(
        [str(python), "-m", "pip", "freeze", "--exclude-editable"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    target = _ROOT / f"requirements-lock-{platform.system().lower()}.txt"
    target.write_text(out.stdout, encoding="utf-8", newline="\n")
    print(f"wrote {target.name} ({len(out.stdout.splitlines())} packages)")


def _task_clean(args):
    removed = 0
    for folder, dirs, _files in os.walk(_ROOT):
        dirs[:] = [d for d in dirs if d not in {".venv", ".git", "data", "results", "temp"}]
        for name in list(dirs):
            if (
                name in _CACHE_DIRS
                or name.endswith(".egg-info")
                or (Path(folder) == _ROOT and name in _BUILD_DIRS)
            ):
                shutil.rmtree(Path(folder) / name, ignore_errors=True)
                dirs.remove(name)
                removed += 1
    print(f"removed {removed} cache or build folders")


def _task_exec(args):
    command = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    if not command:
        raise SystemExit("usage: python scripts/dev.py exec -- <command>")
    python = _require_venv()
    # put the venv first on PATH so plain names like "pytest" or "python" resolve there
    bin_dir = str(python.parent)
    env = dict(
        os.environ, PATH=bin_dir + os.pathsep + os.environ.get("PATH", ""), VIRTUAL_ENV=str(_VENV)
    )
    print("+ " + " ".join(command), flush=True)
    raise SystemExit(subprocess.run(command, cwd=_ROOT, env=env).returncode)


def main():
    parser = argparse.ArgumentParser(description="budgetick development tasks")
    sub = parser.add_subparsers(dest="task", required=True)

    setup = sub.add_parser("setup", help="create .venv and install the package")
    setup.add_argument(
        "--extras",
        default="dev",
        help="comma separated extras, default: dev (use dev,gpu for gpu work)",
    )
    setup.add_argument("--python", help="interpreter used to create the venv")
    setup.set_defaults(func=_task_setup)

    for name, func, help_text in (
        ("check", _task_check, "print environment and hardware facts"),
        ("test", _task_test, "run pytest"),
        ("safetest", _task_safetest, "run pytest with numba bounds checking on"),
        ("mistakes", _task_mistakes, "run the checks for mistakes we already made"),
        ("lint", _task_lint, "run ruff and mypy"),
        ("data", _task_data, "rebuild data/ from temp/ zips"),
        ("freeze", _task_freeze, "write requirements-lock-<os>.txt"),
        ("clean", _task_clean, "remove caches and build output"),
        ("exec", _task_exec, "run a command inside the venv"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("rest", nargs=argparse.REMAINDER)
        p.set_defaults(func=func)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
