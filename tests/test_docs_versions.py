"""Exercise the deployment resolver with release identity and event boundaries."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="The deployment resolver runs on Ubuntu Bash."
)


@pytest.mark.parametrize(
    ("event", "version", "ref", "alias", "conclusion", "prerelease", "tag_sha", "ok"),
    [
        ("push", "", "", "", "", "false", "abc", True),
        ("workflow_dispatch", "0.5.0", "v0.5.0", "latest", "", "false", "abc", True),
        ("workflow_dispatch", "0.4.12", "v0.4.12", "latest", "", "false", "abc", True),
        ("workflow_dispatch", "0.5", "v0.5.0", "", "", "false", "abc", False),
        ("workflow_dispatch", "dev", "main", "latest", "", "false", "abc", False),
        ("workflow_dispatch", "0.5.0", "main", "", "", "false", "other", False),
        ("workflow_dispatch", "0.5.0", "v0.5.0", "", "", "true", "abc", False),
        ("workflow_run", "", "", "", "failure", "false", "abc", True),
        ("workflow_run", "", "", "", "success", "true", "abc", True),
        ("workflow_run", "", "", "", "success", "false", "other", False),
        ("workflow_run", "", "", "", "success", "false", "abc", True),
    ],
)
def test_resolve_source(
    tmp_path: Path,
    event: str,
    version: str,
    ref: str,
    alias: str,
    conclusion: str,
    prerelease: str,
    tag_sha: str,
    ok: bool,
) -> None:
    workflow = (ROOT / ".github/workflows/docs.yml").read_text()
    block = workflow.split("        run: |\n", 1)[1].split("\n  build:", 1)[0]
    script = "\n".join(line[10:] for line in block.splitlines())
    gh = tmp_path / "gh"
    gh.write_text(
        '#!/bin/bash\nif [ "$1" = release ]; then echo "$PRE"; '
        'elif [[ "$2" == */commits/v* ]]; then echo "$TAG_SHA"; '
        "else echo abc; fi\n"
    )
    gh.chmod(0o755)
    output = tmp_path / "output"
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        EVENT=event,
        GITHUB_SHA="abc",
        GITHUB_REPOSITORY="example/repo",
        GITHUB_OUTPUT=str(output),
        RUN_CONCLUSION=conclusion,
        RUN_EVENT="release",
        RUN_TAG="v0.5.0",
        RUN_SHA="abc",
        INPUT_REF=ref,
        INPUT_VERSION=version,
        INPUT_ALIAS=alias,
        PRE=prerelease,
        TAG_SHA=tag_sha,
    )
    result = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    if ok:
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        skipped = event == "workflow_run" and (
            conclusion != "success" or prerelease == "true"
        )
        assert values["skip"] == str(skipped).lower()
        if not skipped:
            assert values["ref"] == "abc"
            assert values["version"] == (
                "dev" if event == "push" else version or "0.5.0"
            )
