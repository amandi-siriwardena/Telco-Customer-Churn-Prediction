"""Collect all source code (src/*.py and notebook code cells) into report/appendix_source_code.md.

The coursework requires the full source code in the report appendix as text, not screenshots.
Run from the project root:  python scripts/build_appendix.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "appendix_source_code.md"

parts = []
section = 1
for py in sorted((ROOT / "src").glob("*.py")):
    if py.name == "__init__.py":
        continue
    parts.append(f"## A.{section} src/{py.name}\n\n```python\n{py.read_text().rstrip()}\n```\n")
    section += 1

for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(nb_path, as_version=4)
    code = "\n\n".join(c.source.rstrip() for c in nb.cells if c.cell_type == "code" and c.source.strip())
    parts.append(f"## A.{section} notebooks/{nb_path.name}\n\n```python\n{code}\n```\n")
    section += 1

OUT.write_text("\n".join(parts))
print(f"Wrote {OUT.relative_to(ROOT)} ({section - 1} files)")
