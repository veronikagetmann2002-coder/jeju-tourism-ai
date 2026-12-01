from datetime import datetime
import os
from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def _replace_notebook(notebook: nbformat.NotebookNode, notebook_path: Path) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=notebook_path.parent,
            suffix=".ipynb",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        nbformat.write(notebook, temporary_path)
        os.replace(temporary_path, notebook_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    notebook_dir = project_root / "notebooks"
    notebook_paths = sorted(notebook_dir.glob("[0-9][0-9]_*.ipynb"))
    if not notebook_paths:
        raise FileNotFoundError(f"No numbered notebooks found in {notebook_dir}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = project_root / "reports" / "notebook_runs" / timestamp

    for index, notebook_path in enumerate(notebook_paths, start=1):
        print(f"[{index}/{len(notebook_paths)}] Running {notebook_path.name}", flush=True)
        notebook = nbformat.read(notebook_path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=3600,
            kernel_name="python3",
            resources={"metadata": {"path": str(project_root)}},
        )

        try:
            client.execute()
        except CellExecutionError as error:
            output_dir.mkdir(parents=True, exist_ok=False)
            output_path = output_dir / notebook_path.name
            nbformat.write(notebook, output_path)
            raise RuntimeError(
                f"{notebook_path.name} failed. The original notebook was not replaced; "
                f"partial execution output was saved to {output_path}"
            ) from error

        _replace_notebook(notebook, notebook_path)
        print(f"    Replaced source with executed notebook: {notebook_path}", flush=True)

    print(f"All {len(notebook_paths)} notebooks completed and saved in {notebook_dir}")


if __name__ == "__main__":
    main()
