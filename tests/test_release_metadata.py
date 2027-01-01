"""Tests for the release metadata consistency gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any


def _load_checker() -> Callable[[Path, str | None], None]:
    script = Path(__file__).parents[1] / "scripts" / "check_release_metadata.py"
    spec = importlib.util.spec_from_file_location("check_release_metadata", script)
    if spec is None or spec.loader is None:
        msg = f"Could not load {script}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(
        "Callable[[Path, str | None], None]", cast("Any", module).check_release_metadata
    )


check_release_metadata = _load_checker()
RELEASE_DOI = "10.5281/zenodo.123"
ALL_VERSIONS_DOI = "10.5281/zenodo.100"


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def _write_metadata(
    root: Path,
    *,
    project_version: str = "1.2.3",
    citation_version: str = "1.2.3",
    citation_date: str = "2026-09-22",
    changelog_date: str = "2026-09-22",
) -> None:
    root.joinpath("pyproject.toml").write_text(
        f'[project]\nname = "example"\nversion = "{project_version}"\n',
        encoding="utf-8",
    )
    root.joinpath("CITATION.cff").write_text(
        f'version: "{citation_version}"\ndate-released: "{citation_date}"\n'
        "identifiers:\n"
        f'  - type: doi\n    value: "{RELEASE_DOI}"\n'
        f'    description: "Zenodo archive for release {citation_version}"\n'
        f'  - type: doi\n    value: "{ALL_VERSIONS_DOI}"\n'
        '    description: "Zenodo archive for all versions"\n',
        encoding="utf-8",
    )
    root.joinpath("CHANGELOG.md").write_text(
        f"# Changelog\n\n## [{project_version}] - {changelog_date}\n",
        encoding="utf-8",
    )
    root.joinpath("docs").mkdir(exist_ok=True)
    for relative in ("README.md", "docs/citation.md"):
        root.joinpath(relative).write_text(
            "```bibtex\n@software{example,\n"
            f"  version = {{{citation_version}}},\n"
            f"  doi = {{{RELEASE_DOI}}},\n}}\n```\n",
            encoding="utf-8",
        )


def test_release_metadata_accepts_consistent_values(tmp_path: Path) -> None:
    _write_metadata(tmp_path)

    check_release_metadata(tmp_path, "v1.2.3")


@pytest.mark.parametrize(
    ("overrides", "tag", "message"),
    [
        ({}, "v9.9.9", "release tag"),
        ({"citation_version": "1.2.2"}, "v1.2.3", "CITATION.cff version"),
        ({"citation_date": "2026-09-21"}, "v1.2.3", "date-released"),
    ],
)
def test_release_metadata_rejects_inconsistency(
    tmp_path: Path,
    overrides: dict[str, str],
    tag: str,
    message: str,
) -> None:
    _write_metadata(tmp_path, **overrides)

    with pytest.raises(ValueError, match=message):
        check_release_metadata(tmp_path, tag)


@pytest.mark.parametrize("relative", ["README.md", "docs/citation.md"])
@pytest.mark.parametrize("failure", ["missing", "stale", "no-version", "duplicate"])
def test_release_rejects_unusable_copyable_citation(tmp_path, relative, failure):
    _write_metadata(tmp_path)
    path = tmp_path / relative
    text = path.read_text(encoding="utf-8")
    if failure == "missing":
        path.unlink()
    else:
        if failure == "stale":
            text = text.replace("{1.2.3}", "{1.2.2}")
        elif failure == "no-version":
            text = text.replace("  version = {1.2.3},\n", "")
        else:
            text += "  version = {1.2.3},\n"
        path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="citation"):
        check_release_metadata(tmp_path, "v1.2.3")


def _write_development_metadata(
    root: Path,
    *,
    project_version: str = "0.5.0.dev0",
    citation_version: str = "0.4.12",
) -> None:
    _write_metadata(
        root, project_version=project_version, citation_version=citation_version
    )
    root.joinpath("CHANGELOG.md").write_text(
        f"# Changelog\n\n## [Unreleased]\n\n## [{citation_version}] - 2026-09-22\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("development", "stable"),
    [("0.5.0.dev0", "0.4.12"), ("0.10.0.dev7", "0.9.12")],
)
def test_development_retains_stable_citation(
    tmp_path, monkeypatch, development, stable, capsys
):
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    _write_development_metadata(
        tmp_path, project_version=development, citation_version=stable
    )
    check_release_metadata(tmp_path)
    output = capsys.readouterr().out
    assert f"{development} (unreleased)" in output
    assert f"citation remains {stable}" in output


@pytest.mark.parametrize("relative", ["README.md", "docs/citation.md"])
def test_development_citation_examples_keep_the_last_stable_version(
    tmp_path, monkeypatch, relative
):
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    _write_development_metadata(tmp_path)
    path = tmp_path / relative
    path.write_text(
        path.read_text(encoding="utf-8").replace("{0.4.12}", "{0.5.0.dev0}"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="citation versions"):
        check_release_metadata(tmp_path)


@pytest.mark.parametrize("from_environment", [False, True])
def test_development_cannot_pass_production_release_tag(
    tmp_path, monkeypatch, from_environment
):
    _write_development_metadata(tmp_path)
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    tag = "v0.5.0.dev0"
    if from_environment:
        monkeypatch.setenv("RELEASE_TAG", tag)
    with pytest.raises(ValueError, match="cannot be published"):
        check_release_metadata(tmp_path, None if from_environment else tag)


@pytest.mark.parametrize("citation", ["0.5.0", "0.6.0", "0.4.13.dev0"])
def test_development_rejects_nonstable_or_future_citation(
    tmp_path, monkeypatch, citation
):
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    _write_development_metadata(tmp_path, citation_version=citation)
    with pytest.raises(ValueError, match="stable"):
        check_release_metadata(tmp_path)


@pytest.mark.parametrize(
    ("changelog", "message"),
    [
        ("## [0.4.12] - 2026-09-22\n", "Unreleased"),
        (
            "## [Unreleased]\n## [0.5.0.dev0] - 2026-09-22\n## [0.4.12] - 2026-09-22\n",
            "dated release heading",
        ),
        ("## [Unreleased]\n", "no dated"),
        ("## [Unreleased]\n## [0.4.12] - 2026-09-21\n", "date-released"),
    ],
)
def test_development_requires_consistent_unreleased_and_cited_history(
    tmp_path, monkeypatch, changelog, message
):
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    _write_development_metadata(tmp_path)
    tmp_path.joinpath("CHANGELOG.md").write_text(changelog, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_release_metadata(tmp_path)


def test_development_rejects_stale_but_internally_consistent_citation(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    _write_development_metadata(tmp_path, citation_version="0.4.11")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        changelog.read_text(encoding="utf-8") + "\n## [0.4.12] - 2026-09-23\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="most recent stable"):
        check_release_metadata(tmp_path)


@pytest.mark.parametrize("argument", [None, ""])
def test_development_manual_dispatch_accepts_empty_release_tag(
    tmp_path, monkeypatch, argument
):
    _write_development_metadata(tmp_path)
    monkeypatch.setenv("RELEASE_TAG", "")

    check_release_metadata(tmp_path, argument)


def test_release_may_cite_the_doi_for_all_versions(tmp_path):
    """A new release is not archived yet when it is published."""
    _write_metadata(tmp_path)
    citation = tmp_path / "CITATION.cff"
    block = citation.read_text(encoding="utf-8").split("  - type: doi\n")[1]
    _replace(citation, "  - type: doi\n" + block, "")
    for relative in ("README.md", "docs/citation.md"):
        _replace(tmp_path / relative, RELEASE_DOI, ALL_VERSIONS_DOI)

    check_release_metadata(tmp_path, "v1.2.3")


@pytest.mark.parametrize("development", [False, True])
def test_doi_of_another_release_is_rejected(tmp_path, monkeypatch, development):
    monkeypatch.delenv("RELEASE_TAG", raising=False)
    (_write_development_metadata if development else _write_metadata)(tmp_path)
    version = "0.4.12" if development else "1.2.3"
    _replace(tmp_path / "CITATION.cff", f"release {version}", "release 0.4.11")
    with pytest.raises(ValueError, match="labels DOI"):
        check_release_metadata(tmp_path)


def test_relabelled_doi_of_an_earlier_release_is_rejected(tmp_path):
    """The notes of each release record the DOI that belongs to it."""
    _write_metadata(tmp_path)
    releases = tmp_path / "docs/releases"
    releases.mkdir()
    for version, doi in (
        ("1.2.3", RELEASE_DOI),
        ("1.2.1", f"{RELEASE_DOI}4"),
        ("1.10.0", RELEASE_DOI),  # Draft notes may mention the previous release.
    ):
        releases.joinpath(f"{version}.md").write_text(
            f"https://doi.org/{doi}", encoding="utf-8"
        )
    check_release_metadata(tmp_path, "v1.2.3")
    releases.joinpath("1.2.2.md").write_text(
        f"https://doi.org/{RELEASE_DOI}).", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"earlier release, see docs/releases/1\.2\.2"):
        check_release_metadata(tmp_path, "v1.2.3")


@pytest.mark.parametrize("relative", ["README.md", "docs/citation.md"])
@pytest.mark.parametrize(
    ("new", "message"),
    [
        ("", "must cite one DOI"),
        ("  doi = {10.5281/zenodo.99},\n", "must cite one DOI"),
        (f"  doi = {{{ALL_VERSIONS_DOI}}},\n", "different DOIs"),
    ],
)
def test_citation_examples_must_agree_on_a_listed_doi(tmp_path, relative, new, message):
    _write_metadata(tmp_path)
    _replace(tmp_path / relative, f"  doi = {{{RELEASE_DOI}}},\n", new)
    with pytest.raises(ValueError, match=message):
        check_release_metadata(tmp_path, "v1.2.3")


def test_doi_check_reads_unquoted_values_and_the_software_entry_only(tmp_path):
    _write_metadata(tmp_path)
    _replace(tmp_path / "CITATION.cff", f'"{RELEASE_DOI}"', RELEASE_DOI)
    for relative in ("README.md", "docs/citation.md"):
        path = tmp_path / relative
        text = path.read_text(encoding="utf-8")
        path.write_text(
            text + "@article{method,\n  doi = {10.1000/method},\n}\n", encoding="utf-8"
        )
    check_release_metadata(tmp_path, "v1.2.3")
    _replace(tmp_path / "CITATION.cff", "release 1.2.3", "release 1.2.2")
    with pytest.raises(ValueError, match="labels DOI"):
        check_release_metadata(tmp_path, "v1.2.3")
