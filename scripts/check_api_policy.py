"""Validate the published API baseline and documented breaking-change override."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def release_tag(record: object) -> str:
    """Return a stable version tag from GitHub's latest published release.

    Raises:
        ValueError: The record is not a published stable version release.
    """
    if not isinstance(record, dict):
        raise ValueError("release metadata must be an object")
    if record.get("draft") is not False or record.get("prerelease") is not False:
        raise ValueError("the API baseline must be a published stable release")
    tag = record.get("tag_name")
    if not isinstance(tag, str) or not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError("the API baseline tag must have the form vMAJOR.MINOR.PATCH")
    return tag


def require_breaking_entry(changelog: str) -> None:
    """Require a nonempty Unreleased breaking-change list for an API override.

    Raises:
        ValueError: The current changelog has no breaking-change list entry.
    """
    unreleased = re.search(
        r"^## \[Unreleased\]\s*\n(.*?)(?=^## |\Z)",
        changelog,
        flags=re.MULTILINE | re.DOTALL,
    )
    section = (
        re.search(
            r"^### Breaking changes\s*\n(.*?)(?=^### |\Z)",
            unreleased[1],
            flags=re.MULTILINE | re.DOTALL,
        )
        if unreleased
        else None
    )
    if section is None or not re.search(r"^- \S", section[1], re.MULTILINE):
        raise ValueError("API override requires an Unreleased Breaking changes entry")


def main() -> None:
    """Check release JSON or the changelog; invalid metadata fails the gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "breaking-changes"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    content = args.path.read_text(encoding="utf-8")
    if args.mode == "baseline":
        print(release_tag(json.loads(content)))
    else:
        require_breaking_entry(content)


if __name__ == "__main__":
    main()
