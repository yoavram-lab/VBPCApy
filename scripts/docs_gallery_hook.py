"""Render freshly executed gallery files through MkDocs' generated-file API."""

from pathlib import Path
from tempfile import TemporaryDirectory

from build_gallery import build_gallery
from mkdocs.exceptions import PluginError
from mkdocs.plugins import event_priority
from mkdocs.structure.files import File


@event_priority(100)
def on_files(files, config):
    root = Path(__file__).resolve().parents[1]
    # Register the maintained notebook before mkdocs-jupyter handles on_files.
    # Give it a tutorial URL while reading the original source, without a copy.
    notebook = File(
        "tutorials/mixed-missing-table.ipynb",
        str(root / "examples"),
        config["site_dir"],
        config["use_directory_urls"],
    )
    notebook.abs_src_path = str(root / "examples/mixed-missing-table.ipynb")
    notebook.edit_uri = "../examples/mixed-missing-table.ipynb"
    files.append(notebook)
    try:
        with TemporaryDirectory(prefix="vbpca-gallery-") as directory:
            output = Path(directory)
            build_gallery(Path(__file__).resolve().parents[1], output)
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    files.append(
                        File.generated(
                            config,
                            "gallery/" + path.relative_to(output).as_posix(),
                            content=path.read_bytes(),
                        )
                    )
    except Exception as error:
        detail = getattr(error, "stderr", "")
        raise PluginError(f"Executable gallery failed: {error}\n{detail}") from error
    return files
