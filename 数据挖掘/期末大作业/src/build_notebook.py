"""Build and execute the assignment notebook from the percent-format source."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def parse_percent_source(path: Path):
    cells = []
    kind = None
    buffer = []

    def flush():
        nonlocal buffer
        if kind is None:
            return
        text = "\n".join(buffer).strip("\n")
        if text.strip():
            cells.append((kind, text))
        buffer = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %% [markdown]"):
            flush()
            kind = "markdown"
        elif line.startswith("# %%"):
            flush()
            kind = "code"
        elif kind is not None:
            if kind == "markdown" and line.startswith("# "):
                buffer.append(line[2:])
            elif kind == "markdown" and line == "#":
                buffer.append("")
            else:
                buffer.append(line)
    flush()
    return cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="src/notebook_source.py")
    parser.add_argument("--output", default="a2-code-SID1-SID2.ipynb")
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    cells = parse_percent_source(source)

    notebook = nbformat.v4.new_notebook()
    notebook.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13"},
        }
    )
    for kind, text in cells:
        if kind == "markdown":
            notebook.cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            notebook.cells.append(nbformat.v4.new_code_cell(text))

    if not args.no_execute:
        client = NotebookClient(
            notebook,
            timeout=1800,
            kernel_name="python3",
            resources={"metadata": {"path": str(Path.cwd())}},
        )
        client.execute()

    nbformat.write(notebook, output)
    print(f"Wrote {output} with {len(notebook.cells)} cells")


if __name__ == "__main__":
    main()
