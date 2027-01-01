"""Execute docstrings and the actual quickstart/migration Python blocks."""

import argparse
import ast
import doctest
import importlib
import inspect
import re
import sys
import tomllib
from pathlib import Path

import vbpca_py

# Constants and typing aliases do not own an editable docstring. Their examples
# are executed on the API examples page without changing shared typing objects.
PAGE_ONLY_EXPORTS = {
    "DEFAULT_CRITERION_ORDER",
    "RANK_ZERO_SELECTION_SUPPORTED",
    "Float64Array",
    "IndexArray",
    "NumericTraceKey",
    "PhaseTimingKey",
    "PosteriorCovariances",
}
PUBLIC_OBJECTS = (
    *(
        getattr(vbpca_py, name)
        for name in vbpca_py.__all__
        if name not in PAGE_ONLY_EXPORTS
    ),
    importlib.import_module("vbpca_py.legacy").VBPCA,
    importlib.import_module("vbpca_py.legacy").pca_full,
)

PAGES = (
    "README.md",
    "docs/index.md",
    "docs/getting-started/quickstart.md",
    "docs/api/migration-05.md",
    "docs/api/examples.md",
    "docs/howto/sklearn-recipes.md",
)


def check_examples(root, *, require_wheel=False):  # noqa: PLR0912 - validate object and page examples together
    """Collect runnable examples from their real source and fail on any error.

    Returns:
        Source names and executed example counts.

    Raises:
        RuntimeError: An example is missing/fails or a wheel was required.
    """
    if require_wheel and not Path(vbpca_py.__file__).resolve().is_relative_to(
        Path(sys.prefix).resolve()
    ):
        raise RuntimeError(
            "Documentation checks require an installed wheel, not an editable checkout"
        )
    if require_wheel:
        with (root / "pyproject.toml").open("rb") as handle:
            expected_version = tomllib.load(handle)["project"]["version"]
        if vbpca_py.__version__ != expected_version:
            raise RuntimeError(
                f"Installed version {vbpca_py.__version__!r} differs from "
                f"source version {expected_version!r}"
            )
    runner = doctest.DocTestRunner()
    counts = {}
    for obj in PUBLIC_OBJECTS:
        name = f"{obj.__module__}.{obj.__name__}"
        module = inspect.getmodule(obj)
        examples = doctest.DocTestFinder().find(obj, name=name, globs=vars(module))
        count = sum(len(example.examples) for example in examples)
        if not count:
            raise RuntimeError(f"Public API has no executed examples: {name}")
        for example in examples:
            runner.run(example)
        counts[name] = count
    result = runner.summarize()
    if result.failed:
        raise RuntimeError(f"Public API doctests failed: {result.failed}")
    covered = set()
    for filename in PAGES:
        source = (root / filename).read_text()
        blocks = re.findall(r"^```python\n(.*?)^```", source, re.MULTILINE | re.DOTALL)
        if not blocks:
            raise RuntimeError(f"Page has no Python examples: {filename}")
        namespace = {"__name__": "__documented_example__"}
        for index, block in enumerate(blocks):
            if filename == "docs/api/examples.md":
                declared = set(
                    re.findall(r"^# API: (.+)$", block, re.MULTILINE)[0].split()
                )
                used = {
                    node.id
                    for node in ast.walk(ast.parse(block))
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                }
                if missing := declared - used:
                    raise RuntimeError(
                        f"Example declares unused exports: {sorted(missing)}"
                    )
                covered.update(declared)
            exec(compile(block, f"{filename}:block-{index + 1}", "exec"), namespace)  # noqa: S102 - execute trusted repository documentation verbatim
        counts[filename] = len(blocks)
    if covered != set(vbpca_py.__all__):
        raise RuntimeError(
            f"API example coverage differs from exports: "
            f"missing={sorted(set(vbpca_py.__all__) - covered)}, "
            f"unknown={sorted(covered - set(vbpca_py.__all__))}"
        )
    print(
        f"Executed {result.attempted} public API doctests and {sum(counts[p] for p in PAGES)} actual documentation blocks"
    )
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-wheel", action="store_true")
    check_examples(
        Path(__file__).resolve().parents[1],
        require_wheel=parser.parse_args().require_wheel,
    )
