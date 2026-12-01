from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    notebook_dir = project_root / "notebooks"
    notebook_paths = sorted(notebook_dir.glob("[0-9][0-9]_*.ipynb"))
    if not notebook_paths:
        raise FileNotFoundError(f"No numbered notebooks found in {notebook_dir}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_root / "reports" / "notebook_runs" / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    for index, notebook_path in enumerate(notebook_paths, start=1):
        print(f"[{index}/{len(notebook_paths)}] Running {notebook_path.name}", flush=True)
        notebook = nbformat.read(notebook_path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=3600,
            kernel_name="python3",
            resources={"metadata": {"path": str(project_root)}},
        )
        output_path = output_dir / notebook_path.name

        try:
            client.execute()
        except CellExecutionError as error:
            nbformat.write(notebook, output_path)
            raise RuntimeError(
                f"{notebook_path.name} failed. Its partial execution output was saved to "
                f"{output_path}"
            ) from error

        nbformat.write(notebook, output_path)
        print(f"    Saved executed notebook to {output_path}", flush=True)

    print(f"All {len(notebook_paths)} notebooks completed. Results: {output_dir}")


if __name__ == "__main__":
    main()
