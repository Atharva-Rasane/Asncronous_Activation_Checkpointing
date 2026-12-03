"""Static repository sanity check. Needs no GPU and no third-party packages.

Verifies that the repository's internal references still resolve, which is useful after moving files:
  1. relative Markdown links point to tracked files,
  2. `#include "..."` in our CUDA sources resolve the way nvcc would with the build scripts' -I flags,
  3. source paths named in the PowerShell build scripts exist,
  4. every Python file compiles and its local (non-stdlib, non-pip) imports exist beside it.

Run from anywhere:  python3 tools/check_paths.py
Exit code 0 = all good, 1 = problems found (listed).
"""
import ast
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "third_party"
# Mirrors the -I flags in experiments/01_native_cuda_checkpointing/build.ps1 and experiments/nirajan_experiments/02_checkmate_schedule/src/build.ps1.
INCLUDE_DIRS = [THIRD / "llm.c" / "dev", THIRD / "llm.c", THIRD, THIRD / "cutlass" / "include"]
# Packages installed with pip, so they are not expected as local files.
PIP_PACKAGES = {"numpy", "matplotlib", "plotly", "torch", "cvxpy", "pandas", "scipy", "checkmate", "pytest"}

def _pytest_pythonpath() -> list[Path]:
    pyproject = ROOT / "pyproject.toml"
    if not pyproject.exists():
        return []
    import tomllib
    cfg = tomllib.loads(pyproject.read_text()).get("tool", {}).get("pytest", {}).get("ini_options", {})
    return [ROOT / p for p in cfg.get("pythonpath", [])]


SHARED_DIRS = _pytest_pythonpath()

LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
PS_LITERAL = re.compile(r"'([^'$]+\.(?:cu|cuh|h|py))'")


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.splitlines() if not p.startswith("third_party/")]


def check_markdown(path, problems):
    for target in LINK.findall(path.read_text(encoding="utf-8", errors="replace")):
        if re.match(r"^[a-zA-Z][\w+.-]*:", target) or target.startswith("#"):
            continue  # URL, mailto:, or in-page anchor
        file_part = unquote(target.split("#", 1)[0])
        if file_part and not (path.parent / file_part).exists():
            problems.append(f"{path.relative_to(ROOT)}: broken link -> {target}")


def check_includes(path, problems):
    for name in INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace")):
        # nvcc/gcc search the including file's directory first, then each -I directory.
        if not any((d / name).exists() for d in [path.parent, *INCLUDE_DIRS]):
            problems.append(f'{path.relative_to(ROOT)}: #include "{name}" not found')


def check_powershell(path, problems):
    for literal in PS_LITERAL.findall(path.read_text(encoding="utf-8", errors="replace")):
        candidates = [path.parent / literal, THIRD / "llm.c" / literal]
        if not any(c.exists() for c in candidates):
            problems.append(f"{path.relative_to(ROOT)}: '{literal}' not found")


def check_python(path, problems):
    try:
        # Parse bytes, as the interpreter does, so a UTF-8 BOM (common from Windows editors) is accepted.
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except SyntaxError as error:
        problems.append(f"{path.relative_to(ROOT)}: syntax error: {error}")
        return
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module.split(".")[0]]
        for name in names:
            if name in sys.stdlib_module_names or name in PIP_PACKAGES:
                continue
            # tests/ import from their parent folder; shared modules live in pyproject's pytest `pythonpath`.
            search = [path.parent] + ([path.parent.parent] if path.parent.name == "tests" else []) + SHARED_DIRS
            if not any((d / f"{name}.py").exists() or (d / name).is_dir() for d in search):
                problems.append(f"{path.relative_to(ROOT)}: local import '{name}' not found beside the script")
    # A local file that shadows a stdlib module breaks imports elsewhere (e.g. profile.py vs cProfile).
    if path.stem in sys.stdlib_module_names:
        problems.append(f"{path.relative_to(ROOT)}: file name shadows stdlib module '{path.stem}'")


def main():
    problems, counts = [], {"md": 0, "cuda": 0, "ps1": 0, "py": 0}
    for path in tracked_files():
        if not path.exists():
            continue
        if path.suffix == ".md":
            check_markdown(path, problems); counts["md"] += 1
        elif path.suffix in (".cu", ".cuh", ".h"):
            check_includes(path, problems); counts["cuda"] += 1
        elif path.suffix == ".ps1":
            check_powershell(path, problems); counts["ps1"] += 1
        elif path.suffix == ".py":
            check_python(path, problems); counts["py"] += 1
    print("checked " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for p in problems:
        print("  PROBLEM", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
