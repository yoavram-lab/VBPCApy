"""The API baseline and override come from release metadata and current notes."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CHECKER = ROOT / "scripts/check_api_policy.py"
POLICY = runpy.run_path(str(CHECKER))


@pytest.mark.parametrize(
    "record",
    [
        None,
        {"tag_name": "v1.0.0", "draft": True, "prerelease": False},
        {"tag_name": "v1.0.0rc1", "draft": False, "prerelease": True},
        {"tag_name": "v1.0.0", "prerelease": False},
        {"tag_name": "v1.0.0; echo unsafe", "draft": False, "prerelease": False},
    ],
)
def test_invalid_baseline_metadata_fails(record):
    with pytest.raises(ValueError):
        POLICY["release_tag"](record)


@pytest.mark.parametrize("tag", ["v0.7.0", "v1.10.2"])
def test_stable_published_release_is_the_baseline(tag):
    assert (
        POLICY["release_tag"]({"tag_name": tag, "draft": False, "prerelease": False})
        == tag
    )


@pytest.mark.parametrize(
    "text",
    [
        "## [Unreleased]\n### Added\n- A feature\n",
        "## [Unreleased]\n### Breaking changes\n\n### Added\n- A feature\n",
        "## [Unreleased]\n## [0.7.0]\n### Breaking changes\n- Old removal\n",
        "## [Unreleased]\n### Breaking changes\n- \n",
    ],
)
def test_override_needs_current_breaking_entry(text):
    with pytest.raises(ValueError, match="Unreleased Breaking changes"):
        POLICY["require_breaking_entry"](text)


def test_documented_current_break_is_accepted():
    POLICY["require_breaking_entry"](
        "## [Unreleased]\n### Breaking changes\n- Removed API; use replacement.\n"
        "### Added\n- Another feature\n## [0.7.0]\n"
    )


@pytest.mark.skipif(os.name != "posix", reason="The API gate runs on Ubuntu Bash.")
@pytest.mark.parametrize(
    (
        "release_status",
        "valid_release",
        "tool_status",
        "diagnostic",
        "allowed",
        "notes",
        "ok",
    ),
    [
        (0, True, 0, False, False, False, True),
        (3, True, 0, False, True, True, False),
        (0, False, 0, False, True, True, False),
        (0, True, 1, True, False, True, False),
        (0, True, 1, True, True, False, False),
        (0, True, 1, True, True, True, True),
        (0, True, 2, True, True, True, False),
        (0, True, 137, True, True, True, False),
        (0, True, 1, False, True, True, False),
    ],
)
def test_gate_uses_published_release_and_fails_closed(
    tmp_path, release_status, valid_release, tool_status, diagnostic, allowed, notes, ok
):
    workflow = (ROOT / ".github/workflows/api-compatibility.yml").read_text()
    block = workflow.split("        run: |\n", 1)[1]
    script = "\n".join(line[10:] for line in block.splitlines())
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / CHECKER.name).write_text(CHECKER.read_text())
    record = {"tag_name": "v0.7.0", "draft": False, "prerelease": not valid_release}
    (tmp_path / "gh").write_text(
        f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(record)}\nJSON\nexit {release_status}\n"
    )
    # git describe would give a different, unpublished tag; the gate must fetch
    # the published tag, including when it is on a different release branch.
    (tmp_path / "git").write_text(
        '#!/bin/sh\nif [ "$1" = describe ]; then echo v9.0.0rc1; exit 0; fi\n'
        'printf "%s\\n" "$*" > "$CALLS"\n'
    )
    message = (
        "src/vbpca_py/estimators.py:53: VBPCA.fit: removed" if diagnostic else "failure"
    )
    (tmp_path / "uvx").write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALLS"\n'
        f"echo '{message}'\nexit {tool_status}\n"
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## [Unreleased]\n"
        + ("### Breaking changes\n- Removed old API.\n" if notes else "")
    )
    for name in ("gh", "git", "uvx"):
        (tmp_path / name).chmod(0o755)
    calls = tmp_path / "calls"
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            CALLS=str(calls),
            GITHUB_REPOSITORY="example/repo",
            GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
            BREAKING_ALLOWED=str(allowed).lower(),
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    if release_status == 0 and valid_release:
        assert "refs/tags/v0.7.0:refs/tags/v0.7.0" in calls.read_text()
        assert "--against v0.7.0" in calls.read_text()
    else:
        assert not calls.exists()
