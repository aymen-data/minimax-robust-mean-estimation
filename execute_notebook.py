"""Exécuter le carnet v2.4 dans un noyau Jupyter et sauvegarder une copie."""
import argparse
import os
from pathlib import Path
import sys
import sysconfig
from tempfile import NamedTemporaryFile


def prepend_environment(name, path):
    previous = os.environ.get(name)
    os.environ[name] = str(path) if not previous else str(path) + os.pathsep + previous


def run(kit, output):
    kit, output = kit.resolve(), output.resolve()
    source = kit / "Audit_Hammami_v2_4.ipynb"
    if output == source:
        raise ValueError("Choisir un nom différent du carnet fourni.")
    if not (kit / "ml" / "optdigits.zip").is_file():
        raise FileNotFoundError("Extraire le kit complet avant de lancer le carnet.")

    # Give the installed python3 kernelspec and its Python interpreter precedence.
    prepend_environment("PATH", Path(sysconfig.get_path("scripts")))
    if Path(sys.executable).parent != Path(sysconfig.get_path("scripts")):
        prepend_environment("PATH", Path(sys.executable).parent)
    prepend_environment("JUPYTER_PATH", Path(sys.prefix) / "share" / "jupyter")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTHONUTF8", "1")
    from nbclient import NotebookClient
    import nbformat

    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    executor = NotebookClient(
        notebook, kernel_name="python3", timeout=1200, allow_errors=False,
        resources={"metadata": {"path": str(kit)}},
    )
    executor.execute(cwd=str(kit))
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    images = sum("image/png" in o.get("data", {}) for c in code_cells for o in c.outputs)
    if len(code_cells) != 13 or images != 3 or any(c.execution_count is None for c in code_cells):
        raise RuntimeError("Le carnet v2.4 doit terminer ses 13 cellules de code et produire trois figures.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".ipynb",
                            dir=output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        nbformat.write(notebook, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"13 cellules exécutées, 3 figures intégrées. Copie enregistrée dans {output}")


if __name__ == "__main__":
    kit_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=kit_dir / "Audit_Hammami_v2_4_reexecute.ipynb",
                        help="Emplacement de la copie exécutée")
    args = parser.parse_args()
    run(kit_dir, args.output)
