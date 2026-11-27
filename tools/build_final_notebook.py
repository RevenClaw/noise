"""Build notebooks/final_submission.ipynb from the src/ modules + report sections.

The notebook is self-contained: it writes src/*.py with %%writefile, so the same
file runs on Kaggle (no repo checkout) and locally (rewrites identical files).

Report text and analysis code live in tools/nb_sections/NN_*.txt. Inside a
section file, a line `%% md` or `%% code` starts a new cell.

    python tools/build_final_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["data", "features", "features_extra", "windows", "features_harm", "augment", "cv", "models", "noise",
           "v2_noise", "prior_em", "v3_ensemble", "win_model", "extra_members", "aug_train"]
MODULES_AFTER = "00_"  # module cells are inserted after the section files starting with this prefix


def parse_section(text: str):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.strip() in ("%% md", "%% code"):
            if kind is not None:
                cells.append((kind, "\n".join(buf).strip("\n")))
            kind, buf = line.strip()[3:], []
        else:
            buf.append(line)
    if kind is not None:
        cells.append((kind, "\n".join(buf).strip("\n")))
    return [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells if s]


def module_cells():
    cells = [nbf.v4.new_markdown_cell(
        "## Source code\nThe modules below are the same files as `src/` in the GitHub repo. Writing them from the "
        "notebook keeps it self-contained on Kaggle.")]
    cells.append(nbf.v4.new_code_cell("os.makedirs('src', exist_ok=True)\nopen('src/__init__.py', 'w').close()"))
    for m in MODULES:
        cells.append(nbf.v4.new_code_cell(f"%%writefile src/{m}.py\n" + (ROOT / "src" / f"{m}.py").read_text()))
    return cells


def build():
    nb = nbf.v4.new_notebook()
    sections = sorted((ROOT / "tools" / "nb_sections").glob("*.txt"))
    for sec in sections:
        nb.cells.extend(parse_section(sec.read_text()))
        if sec.name.startswith(MODULES_AFTER):
            nb.cells.extend(module_cells())
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "notebooks" / "final_submission.ipynb"
    nbf.write(nb, out)
    print("wrote", out, len(nb.cells), "cells")


if __name__ == "__main__":
    build()
