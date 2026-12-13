"""Create code.zip at the repository root from code/ (agent, evaluator, traces, reports), excluding secrets and scratch."""
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
OUT = CODE.parent / "code.zip"
EXCLUDE_DIRS = {"__pycache__", "runs", ".venv", "node_modules", ".pytest_cache"}
EXCLUDE_FILES = {".env"}

if OUT.exists():
    OUT.replace(OUT.with_name("code.previous.zip"))
n = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(CODE.rglob("*")):
        rel = p.relative_to(CODE)
        if p.is_dir() or any(part in EXCLUDE_DIRS for part in rel.parts) or p.name in EXCLUDE_FILES:
            continue
        z.write(p, rel.as_posix())
        n += 1
print(f"wrote {OUT} with {n} files")
for need in ("evaluation/evaluation.md", "evaluation/usage_report.md", "README.md", "main.py"):
    if not (CODE / need).exists():
        print(f"WARNING: {need} is missing")
