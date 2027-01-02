"""Fail when a function that uses OpenSearch has less than 90% line coverage.

Usage, after ``pytest --cov=src --cov=airflow/dags --cov-report=json``::

    python scripts/check_opensearch_coverage.py coverage.json

A function counts when it lives in the OpenSearch package or the hybrid indexer,
or when its code mentions OpenSearch. New callers are picked up without a list to
maintain.
"""

import ast
import json
import sys
from pathlib import Path

THRESHOLD = 90.0
ROOTS = ("src", "airflow/dags")
ALWAYS = ("src/services/opensearch/", "src/services/indexing/hybrid_indexer.py")


def uses_opensearch(node: ast.AST) -> bool:
    for child in ast.walk(node):
        name = getattr(child, "id", None) or getattr(child, "attr", None) or getattr(child, "arg", None)
        if isinstance(name, str) and "opensearch" in name.lower():
            return True
    return False


def functions(node: ast.AST, prefix: str = ""):
    """Yield (qualified name, node) in the naming scheme of coverage.py."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + child.name, child
            yield from functions(child, f"{prefix}{child.name}.")
        elif isinstance(child, ast.ClassDef):
            yield from functions(child, f"{prefix}{child.name}.")
        else:
            yield from functions(child, prefix)


def check(report: dict, root: Path) -> tuple[list[str], int]:
    """Return the functions below the threshold and how many were checked."""
    files = {name.replace("\\", "/"): data for name, data in report["files"].items()}
    failures, checked = [], 0
    for source_root in ROOTS:
        for path in sorted((root / source_root).rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            for name, node in functions(ast.parse(path.read_text(encoding="utf-8"))):
                if not (relative.startswith(ALWAYS) or uses_opensearch(node)):
                    continue
                checked += 1
                measured = files.get(relative, {}).get("functions", {}).get(name)
                percent = measured["summary"]["percent_covered"] if measured else 0.0
                if percent < THRESHOLD:
                    failures.append(f"{relative}::{name} {percent:.0f}%")
    return failures, checked


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    failures, checked = check(report, Path.cwd())
    print(f"{checked} OpenSearch functions checked, {len(failures)} below {THRESHOLD:.0f}%")
    print("\n".join(failures))
    return 1 if failures or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
