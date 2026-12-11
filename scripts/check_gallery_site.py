"""Verify rendered/downloaded source, results and figures after a strict build."""

import argparse
import ast
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
from build_gallery import EXAMPLES


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


class _CodeBlocks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.current = None

    def handle_starttag(self, tag, attrs):  # noqa: ARG002 - HTMLParser callback signature
        if tag == "code":
            self.current = []

    def handle_endtag(self, tag):
        if tag == "code" and self.current is not None:
            self.blocks.append("".join(self.current).strip())
            self.current = None

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)


def _check_api_reference(root, site):
    page = (site / "api/vbpca/index.html").read_text()
    for module, filename, method in (
        ("vbpca_py.VBPCA", "estimators.py", "_assign_result"),
        ("vbpca_py.legacy.VBPCA", "legacy.py", "fit"),
    ):
        source = ast.parse((root / "src/vbpca_py" / filename).read_text())
        cls = next(
            n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "VBPCA"
        )
        assignments = next(
            n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method
        )
        names = {
            n.attr
            for n in ast.walk(assignments)
            if isinstance(n, ast.Attribute)
            and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name)
            and n.value.id == "self"
            and n.attr.endswith("_")
            and not n.attr.startswith("_")
        }
        for name in names:
            _require(
                f'title="{module}.{name}"' in page,
                f"Fitted attribute missing from reference: {module}.{name}",
            )
    for filename in ("vbpca", "preprocessing"):
        rendered = (site / f"api/{filename}/index.html").read_text()
        anchors = re.findall(r'id="(vbpca_py[^" ]+)"', rendered)
        _require(
            not any(
                part.startswith("_")
                for anchor in anchors
                for part in anchor.split(".")[2:]
            ),
            f"Private member rendered on {filename} reference page",
        )


def check_site(root, site):
    """Check the output of the actual documentation build, including images.

    Returns:
        Number of executed gallery examples.
    """
    _check_api_reference(root, site)
    _require(
        not (site / "IMPLEMENTATION_PLAN").exists()
        and not (site / "IMPLEMENTATION_PLAN.html").exists()
        and not (site / "IMPLEMENTATION_PLAN.md").exists(),
        "Internal implementation plan was published",
    )
    notebook = site / "tutorials/mixed-missing-table/index.html"
    _require(notebook.is_file(), "Worked notebook was not rendered in the site")
    _require(
        "entirely synthetic" in notebook.read_text(),
        "Rendered notebook is missing its data provenance",
    )
    download = re.search(r'href="([^"]+\.ipynb)"', notebook.read_text())
    _require(
        download is not None and download.group(1) == "mixed-missing-table.ipynb",
        "Notebook download must stay relative to its rendered versioned page",
    )
    notebook_source = site / "tutorials/mixed-missing-table/mixed-missing-table.ipynb"
    _require(
        notebook_source.is_file()
        and notebook_source.read_bytes()
        == (root / "examples/mixed-missing-table.ipynb").read_bytes(),
        "Downloadable notebook differs from maintained source",
    )
    if "provider: mike" in (root / "mkdocs.yml").read_text():
        for page in [site / "index.html", site / "gallery/dense/index.html"]:
            match = re.search(
                r'<script id="__config" type="application/json">(.*?)</script>',
                page.read_text(),
                re.DOTALL,
            )
            config = json.loads(match.group(1)) if match else {}
            _require(
                (config.get("version") or {}).get("provider") == "mike",
                "Rendered Material version selector is disabled",
            )
    records = json.loads((site / "gallery/manifest.json").read_text())
    _require(
        len(records) == len(EXAMPLES)
        and {r["slug"] for r in records} == {e[0] for e in EXAMPLES},
        "Gallery manifest must include every example exactly once",
    )
    for record in records:
        source = (root / "scripts" / record["script"]).read_text()
        _require(
            hashlib.sha256(source.encode()).hexdigest() == record["source_sha256"],
            "Executed source hash differs",
        )
        directory = site / "gallery" / record["slug"]
        _require(
            (directory / record["script"]).read_text() == source,
            "Downloaded source differs",
        )
        parser = _CodeBlocks()
        parser.feed((directory / "index.html").read_text())
        _require(
            source.strip() in parser.blocks,
            f"Rendered source differs: {record['script']}",
        )
        _require(
            json.loads((directory / "summary.json").read_text()) == record["summary"],
            "Rendered result summary differs",
        )
        for filename, expected_hash in record.get("artifacts", {}).items():
            _require(
                hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                == expected_hash,
                f"Native artifact differs: {filename}",
            )
        for filename in record["figures"]:
            pixels = mpimg.imread(directory / filename)
            _require(
                pixels.shape[0] >= 100 and pixels.shape[1] >= 100,
                "Figure dimensions are too small",
            )
            _require(
                np.isfinite(pixels).all() and np.ptp(pixels) > 0.1,
                "Figure is empty or invalid",
            )
    print(
        f"Verified {len(records)} rendered sources, downloads, result summaries and their nonempty figures"
    )
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, default=Path("site"))
    check_site(Path(__file__).resolve().parents[1], parser.parse_args().site_dir)
