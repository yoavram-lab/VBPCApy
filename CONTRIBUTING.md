# Contributing to VBPCApy

Thank you for your interest in contributing to VBPCApy! We welcome contributions from the community.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR-USERNAME/VBPCApy.git
   cd VBPCApy
   ```
3. **Install [uv](https://docs.astral.sh/uv/)** (recommended Python project manager):
   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
4. **Install [just](https://just.systems/)** (command runner):
   ```bash
   # macOS
   brew install just
   # Linux
   curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to ~/bin
   ```
5. **Sync the development environment**:
   ```bash
   uv sync --extra dev --extra data
   ```
   Or, without uv:
   ```bash
   pip install -e .[dev,data]
   ```

## Development Workflow

### Before Making Changes

1. **Create a new branch** for your feature or bugfix:
   ```bash
   git checkout -b feature/my-new-feature
   ```
   or
   ```bash
   git checkout -b fix/issue-123
   ```

### Making Changes

1. **Write clear, focused code** that solves one problem at a time
2. **Follow the existing code style** (enforced by `ruff`)
3. **Add tests** for new functionality
4. **Update documentation** as needed

### Code Quality

Run these commands before committing (all recipes use `uv run` under the hood):

```bash
# Lint your code
just lint

# Type check
just typecheck

# Run tests
just test

# Or run all checks at once
just ci
```

All checks must pass before your pull request can be merged.

### Commit Messages

- Use clear, descriptive commit messages
- Start with a verb in the present tense (e.g., "Add", "Fix", "Update")
- Keep the first line under 72 characters
- Add details in the body if needed

Example:
```
Add support for sparse matrix input

- Implement CSR matrix handling in VBPCA.fit()
- Add tests for sparse input
- Update documentation
```

## Testing

### Running Tests

```bash
# Run all tests
just test

# Run tests with coverage
just test-cov

# Run specific test file
pytest tests/test_estimators.py

# Run specific test
pytest tests/test_estimators.py::test_vbpca_fit_transform_shapes
```

### Platform coverage

Pull requests run the default test suite on Linux with Python 3.11–3.14 and on
macOS arm64 and Windows x64 with Python 3.12. The native-platform jobs rebuild
this checkout and require all six compiled extension modules before testing;
they also include the replay and stopping-option regressions. Windows uses
checksum-verified Eigen 3.4.0 headers, while macOS records the installed Homebrew
Eigen version in its build log. JUnit results are retained even after a test
failure. Tests with explicit platform or optional-dependency restrictions keep
those restrictions; performance, Octave and documentation suites retain their
separate jobs. The coverage threshold remains in the Linux matrix.

### Writing Tests

- Place tests in the `tests/` directory
- Name test files `test_*.py`
- Name test functions `test_*`
- Use descriptive names that explain what is being tested
- Follow the existing test structure and style

### Public API and internals

- Public API should be exported from `vbpca_py` (package root).
- Internal modules/symbols are prefixed with `_` and may change without deprecation.
- If a change adds new user-facing functionality, ensure it is intentionally exported and documented in README.
- Follow the [API stability and deprecation policy](docs/api/stability.md).
  Deprecations emit a `FutureWarning` that names the replacement and the
  removal release. The *API compatibility* check compares each pull request
  with the latest release using `griffe check`; an intended breaking change
  needs the `breaking-change` label and an entry under **Breaking changes** in
  `CHANGELOG.md`.

## Pull Request Process

1. **Update your branch** with the latest changes from main:
   ```bash
   git fetch origin
   git rebase origin/main
   ```

2. **Push your changes** to your fork:
   ```bash
   git push origin feature/my-new-feature
   ```

3. **Open a Pull Request** on GitHub:
   - Provide a clear title and description
   - Reference any related issues (e.g., "Fixes #123")
   - Explain what changes you made and why
   - Include any breaking changes or migration notes

4. **Respond to feedback**:
   - Address review comments
   - Make requested changes
   - Keep the discussion focused and professional

5. **Wait for approval**:
   - At least one maintainer must approve your PR
   - All CI checks must pass
   - Resolve any merge conflicts

## Code Style

We use `ruff` for linting and formatting. The configuration is in `pyproject.toml`.

Key style guidelines:
- Use Google-style docstrings
- Type hints for all public APIs
- Maximum line length: 88 characters (Black default)
- Import order: standard library, third-party, local

## Documentation

### Docstrings

Use Google-style docstrings for all public functions and classes:

```python
def my_function(param1: int, param2: str) -> bool:
    """Brief description of the function.

    More detailed description if needed.

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of return value.

    Raises:
        ValueError: When param1 is negative.
    """
```

### README Updates

If your changes affect the public API or usage:
- Update the relevant sections in README.md
- Add examples if appropriate
- Update the API reference section

### Execute documentation

`just docs` installs the documentation and plotting extras and executes all
registered gallery scripts during the strict MkDocs build. `just docs-check`
also executes public API doctests collected from their source, runs the actual
quickstart/migration Python blocks and verifies rendered/downloaded source,
result summaries, native artifact hashes and generated figures. Failed gallery
attempts retain copied source, process logs and partial results under
`results/gallery-failures/`; documentation CI uploads them for inspection.

`tests/test_markdown_examples.py` runs every Python block on every page under
`docs/`, in order and in one namespace per page, so each page must define the
data it uses. A block that genuinely cannot run is preceded by
`<!-- docs-test: skip: <reason> -->` and its page must be listed in the test's
`SKIP_ALLOWED`. Pages that import pandas or Polars are skipped where those
extras are missing, except in the documentation CI job, which installs them
and sets `VBPCA_DOCS_REQUIRE_ALL=1`. `just docs-serve` uses the same hook.
Generated gallery files stay in build storage; do not commit them.

The published site is versioned with [mike](https://github.com/jimporter/mike).
Pushes to `main` update the `dev` version. After *Publish to PyPI* succeeds for
a release, its `major.minor.patch` version is built and the `latest` alias moves to
it, unless `latest` already points at a newer release; pre-releases are
not published. To rebuild an earlier release, run the *Deploy docs* workflow
manually with that tag and its version label (the label must match the tag's
exact version). To roll `latest` back after a withdrawn release, run it with the
previous release's tag, its label and `alias=latest`.

Until a release is backfilled, the root opens `dev`. Numeric documentation is
built from a pinned release commit and is not overwritten on subsequent runs.
Manual dispatch may move `latest` to an older release for an explicit rollback.

Builds run with read-only credentials; a separate job pushes the result to
`gh-pages` without force. If two builds finish together, the second fails with
"gh-pages changed while this version was built"; re-run that workflow.

Run `uv run --extra dev --extra docs --extra plot pytest -q -m docs
tests/test_documentation_examples.py` for site and failure-propagation checks.
The dedicated CI matrix builds and installs a wheel, checks that runtime
imports come from that installation, executes the source examples on sklearn
1.8/current and tests the default/pandas/Polars Pipeline/GridSearchCV modes
with their explicit optional dependencies.

### Benchmark and manuscript reproducibility updates

If your changes affect benchmark methodology, model-selection behavior, runtime
controls, outputs, or paper figures/tables:

- Update both `README.md` and `scripts/benchmark_study.md` in the same PR.
- Keep `justfile` benchmark recipes and documentation in sync.
- Document exact supported commands for the affected workflow. Use
  `just --list` to inspect available recipes; the old `bench-study-full`,
  `bench-study-summary` and `bench-study-paper` recipes are retired.
  `just numerical-reference`, `just bench-study-repro` and the commands in
  `scripts/benchmark_study.md` describe current checks. A validation command
  is not a replacement for an approved scientific run protocol.
- Do not commit generated benchmark artifacts (`results/*.csv`, `results/paper/*.png`, etc.);
  reproducibility should rely on deterministic commands and seeds.
- Clearly state whether changes alter locked publication settings or only pilot
   settings.

## Reporting Issues

We provide issue templates for common types of contributions.
When you [open a new issue](https://github.com/yoavram-lab/VBPCApy/issues/new/choose),
choose the template that fits:

| Template | Use for |
|---|---|
| **Bug report** | Crashes, incorrect results, unexpected behaviour |
| **Feature request** | New functionality or enhancements |
| **Documentation** | Missing, unclear, or incorrect docs |

If none of the templates apply, you can still open a blank issue.

## Questions?

- Open an issue with the "question" label
- Check existing issues and discussions first

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Welcome newcomers
- Accept constructive criticism gracefully
- Focus on what is best for the community
- Show empathy towards other community members

### Unacceptable Behavior

- Harassment or discriminatory language
- Trolling or insulting comments
- Personal or political attacks
- Publishing others' private information
- Other conduct that would be considered inappropriate in a professional setting

## License

By contributing to VBPCApy, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be acknowledged in the project documentation and release notes.

Thank you for contributing to VBPCApy!


Source archives include the analysis Python modules and fixed manifests used by
included tests. Generated analysis results are excluded. After building a source
archive, `uv run python scripts/check_sdist_tests.py dist` checks collection from
the extracted tree without using the checkout's analysis modules. Run repository
analysis commands from the checkout or extracted source root after installing
the library and required development dependencies.
