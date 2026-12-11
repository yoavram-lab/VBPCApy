"""Keep the documentation-only redaction narrower than a release rebuild."""

import gzip
import json
import os
import runpy
from pathlib import Path

import pytest

FILTER = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/filter_internal_pages.py")
)["_filter"]


def test_serving_filter_preserves_release_identity_and_unrelated_content(tmp_path):
    version = tmp_path / "0.5.0"
    (version / "IMPLEMENTATION_PLAN").mkdir(parents=True)
    (version / "IMPLEMENTATION_PLAN/index.html").write_text("internal plan")
    (version / "guide").mkdir()
    (version / "guide/index.html").write_text("release guide")
    (version / "source.json").write_bytes(b'{"commit":"release-commit"}\n')
    (tmp_path / "versions.json").write_bytes(
        b'[{"version":"0.5.0","aliases":["latest"]}]\n'
    )
    (version / "search").mkdir()
    retained = {"location": "guide/#safe", "title": "Guide", "text": "User guide"}
    (version / "search/search_index.json").write_text(
        json.dumps({
            "config": {"lang": ["en"]},
            "docs": [
                retained,
                {"location": "IMPLEMENTATION_PLAN/#step", "text": "plan"},
            ],
        })
    )
    xml = b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://example.org/0.5.0/guide/</loc></url><url><loc>https://example.org/0.5.0/IMPLEMENTATION_PLAN/</loc></url></urlset>'
    (version / "sitemap.xml").write_bytes(xml)
    (version / "sitemap.xml.gz").write_bytes(gzip.compress(xml))
    changes = FILTER(tmp_path)
    assert not (version / "IMPLEMENTATION_PLAN/index.html").exists()
    assert (version / "guide/index.html").read_text() == "release guide"
    assert (version / "source.json").read_bytes() == b'{"commit":"release-commit"}\n'
    assert (
        tmp_path / "versions.json"
    ).read_bytes() == b'[{"version":"0.5.0","aliases":["latest"]}]\n'
    index = json.loads((version / "search/search_index.json").read_text())
    assert index == {"config": {"lang": ["en"]}, "docs": [retained]}
    for content in [
        (version / "sitemap.xml").read_bytes(),
        gzip.decompress((version / "sitemap.xml.gz").read_bytes()),
    ]:
        assert b"https://example.org/0.5.0/guide/" in content
        assert b"IMPLEMENTATION_PLAN" not in content
    assert len(changes) == 4
    assert FILTER(tmp_path) == []


@pytest.mark.skipif(os.name == "nt", reason="Windows symlinks need special privileges")
def test_serving_filter_refuses_unexpanded_alias_links(tmp_path):
    target = tmp_path / "0.5.0"
    target.mkdir()
    (tmp_path / "latest").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        FILTER(tmp_path)
    assert target.is_dir()
