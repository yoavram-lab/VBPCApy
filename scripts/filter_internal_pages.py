"""Exclude the historical internal plan from a copied Pages serving artifact.

Release source receipts, version metadata and gh-pages trees remain untouched.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET  # noqa: S405 - trusted MkDocs-generated sitemaps

_NAMES = {"IMPLEMENTATION_PLAN", "IMPLEMENTATION_PLAN.html", "IMPLEMENTATION_PLAN.md"}


def _is_internal(location: str) -> bool:
    return bool(_NAMES.intersection(unquote(urlsplit(location).path).split("/")))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _filter_search(path: Path) -> int:
    index = json.loads(path.read_bytes())
    entries = index["docs"]
    retained = [entry for entry in entries if not _is_internal(entry["location"])]
    if len(retained) != len(entries):
        index["docs"] = retained
        path.write_text(json.dumps(index, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(entries) - len(retained)


def _filter_sitemap(path: Path) -> int:
    original = path.read_bytes()
    xml = gzip.decompress(original) if path.suffix == ".gz" else original
    sitemap = ET.fromstring(xml)  # noqa: S314 - trusted MkDocs-generated sitemaps
    removed = 0
    for entry in list(sitemap):
        location = entry.find("{*}loc")
        if location is not None and location.text and _is_internal(location.text):
            sitemap.remove(entry)
            removed += 1
    if removed:
        updated = ET.tostring(sitemap, encoding="utf-8", xml_declaration=True)
        path.write_bytes(
            gzip.compress(updated, mtime=0) if path.suffix == ".gz" else updated
        )
    return removed


def _filter(root: Path) -> list[dict[str, object]]:
    changes: list[dict[str, object]] = []
    # Alias symlinks have already been expanded into ordinary directories.
    if any(path.is_symlink() for path in root.rglob("*")):
        msg = "Filter only a copied serving artifact without symlinks"
        raise ValueError(msg)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        before = _digest(path)
        internal_page = path.name in _NAMES or (
            path.name == "index.html" and path.parent.name == "IMPLEMENTATION_PLAN"
        )
        if internal_page:
            path.unlink()
        elif path.name == "search_index.json" and path.parent.name == "search":
            _filter_search(path)
        elif path.name in {"sitemap.xml", "sitemap.xml.gz"}:
            _filter_sitemap(path)
        after = _digest(path) if path.exists() else None
        if after != before:
            changes.append({
                "path": str(path.relative_to(root)),
                "before": before,
                "after": after,
            })
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    changes = _filter(args.root)
    args.receipt.write_text(
        json.dumps({"changes": changes}, indent=2) + "\n", encoding="utf-8"
    )
