"""Notebook execution test: the rebuilt Final_Project.ipynb runs end-to-end.

The notebook is executed in memory with nbclient (no ``--inplace``), so the committed
notebook is not overwritten. All cells must finish without an error output.
"""
from __future__ import annotations

import nbformat
import pytest
from nbclient import NotebookClient

FORBIDDEN = ("%%writefile", "unlink(", "shutil.move", "rmtree", "google.colab", "files.upload")


def test_notebook_is_short_and_non_destructive(root):
    nb = nbformat.read(root / "Final_Project.ipynb", as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    source = "\n".join(c.source for c in code_cells)
    assert len(code_cells) <= 20, "integration notebook must stay short"
    for token in FORBIDDEN:
        assert token not in source, f"notebook contains forbidden operation: {token}"
    assert "from src import" in source
    assert "import config" not in source or "from src import cfg" in source


def test_notebook_executes_end_to_end(root):
    nb = nbformat.read(root / "Final_Project.ipynb", as_version=4)
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(root)}})
    client.execute()

    errors = [
        (index, output.ename, output.evalue)
        for index, cell in enumerate(nb.cells) if cell.cell_type == "code"
        for output in cell.get("outputs", []) if output.output_type == "error"
    ]
    assert errors == [], errors

    text = "\n".join(
        output.get("text", "")
        for cell in nb.cells if cell.cell_type == "code"
        for output in cell.get("outputs", []) if output.output_type == "stream"
    )
    # The notebook must reproduce the verified baseline on the untouched test split.
    assert "0.8251686387260865" in text or "0.8252" in text
    assert "HistGradientBoosting" in text
    assert "Train-OOF F1-optimal threshold: 0.62" in text
