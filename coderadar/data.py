"""Extract real query/code pairs from locally installed Python source."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sysconfig
from pathlib import Path
from typing import Iterable

EXCLUDED = {"test", "tests", "site-packages", "dist-packages", "__pycache__", "idlelib", "ensurepip"}

def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

def extract_file(path: Path, root: Path) -> Iterable[dict]:
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, UnicodeError, SyntaxError):
        return
    module = path.relative_to(root).with_suffix("").as_posix()
    def visit(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                yield from visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if not doc or not node.body or node.name.startswith("_"):
                    continue
                query = re.split(r"\n\s*\n|(?<=\.)\s+", doc.strip(), maxsplit=1)[0]
                query = " ".join(query.split())
                if not 15 <= len(query) <= 300 or len(query.split()) < 4:
                    continue
                # Strip documentation before creating code features to prevent query leakage.
                node.body = node.body[1:]
                if not node.body:
                    continue
                code = ast.unparse(node)
                if not 60 <= len(code) <= 5000:
                    continue
                digest = fingerprint(code)
                yield {"id": digest[:20], "query": query, "code": code,
                       "symbol": prefix + node.name, "module": module, "source": str(path.relative_to(root)),
                       "line": node.lineno, "sha256": digest}
    yield from visit(tree.body)

def split_for(module: str, seed: int) -> str:
    # Group by top-level package so closely related functions don't cross splits.
    group = module.split("/")[0]
    value = int(fingerprint(f"{seed}:{group}")[:8], 16) % 100
    return "train" if value < 75 else "validation" if value < 87 else "test"

def build_dataset(out: Path, root: Path | None = None, seed: int = 42) -> dict:
    root = root or Path(sysconfig.get_path("stdlib"))
    rows, seen_code, seen_query = [], set(), set()
    for path in sorted(root.rglob("*.py")):
        if EXCLUDED.intersection(path.relative_to(root).parts):
            continue
        for row in extract_file(path, root):
            query_key = re.sub(r"\W+", " ", row["query"].casefold()).strip()
            if row["sha256"] in seen_code or query_key in seen_query:
                continue
            seen_code.add(row["sha256"])
            seen_query.add(query_key)
            row["split"] = split_for(row["module"], seed)
            rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")}
    if min(counts.values()) == 0:
        raise ValueError(f"Dataset has an empty split: {counts}; choose a larger source root")
    dataset = out / "pairs.jsonl"
    with dataset.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"dataset": "Python standard library source/docstrings" if root == Path(sysconfig.get_path("stdlib")) else "user-supplied Python source",
                "seed": seed, "counts": counts, "total": len(rows),
                "sha256": fingerprint(dataset.read_text()), "license_note": "Python Software Foundation license for standard library; inspect other source licenses before redistribution."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
