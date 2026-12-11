"""Execute bounded public examples and assemble source-matched gallery pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

EXAMPLES = (
    (
        "dense",
        "Missing dense observations",
        "gallery_dense.py",
        "Training reconstructions and conditional projections of independent new rows use different score definitions.",
    ),
    (
        "sparse",
        "Sparse observations and stored zeros",
        "gallery_sparse.py",
        "Blank cells are missing. Both training and probe coordinates retain measured zeros. The tiny dense reference uses the identical observation pattern.",
    ),
    (
        "pipeline",
        "Mixed-data Pipeline and row validation",
        "example_masked_pipeline.py",
        "The original-variable mask reaches the first Pipeline step. Row CV and GridSearchCV fit preprocessing within training splits. Fresh new rows are decoded to original variables and input units.",
    ),
    (
        "selection",
        "Cost versus probe RMS",
        "gallery_selection.py",
        "Both criteria use the same held-out cells and positive capacities. Rank zero has no variational cost. Cost and probe RMS have different units and are plotted on separate axes; these short sweeps do not qualify a selection policy.",
    ),
    (
        "raw-cv",
        "Original-variable cell validation",
        "gallery_raw_cv.py",
        "Each raw-cell training fold fits a fresh encoder with an externally declared vocabulary. Nominal Brier scores, continuous RMSE in input units and unrounded ordinal level-index RMSE describe different targets. This differs from holding out complete rows.",
    ),
    (
        "plots",
        "Scree, loadings and explained variance",
        "gallery_plots.py",
        "Each plot reads the returned fitted state through public plotting helpers. Explained variance is shown both as a ratio and in absolute units.",
    ),
    (
        "uncertainty",
        "Uncertainty for missing cells and new rows",
        "gallery_uncertainty.py",
        "Normal-approximation intervals distinguish reconstruction and observation variance. All 80 held-out cells contribute to descriptive coverage counts; a larger-cap fit checks the numerical endpoint. New-row covariance is in latent coordinates.",
    ),
    (
        "penguins",
        "A public table with natural missing values",
        "gallery_penguins.py",
        "Pinned CC0 Palmer penguins data, training-only mixed-data preprocessing, raw-cell validation and numerical endpoint checks. All 80 artificial assessment cells remain in the comparison.",
    ),
)


def _record_table(records):
    keys = list(records[0])
    lines = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join("---" for _ in keys) + " |",
    ]
    lines.extend(
        "| " + " | ".join(f"{record[key]:.6g}" for key in keys) + " |"
        for record in records
    )
    return "\n".join(lines)


def _execute_gallery(root, destination):
    """Execute scripts in child processes; propagate errors and timeouts.

    Returns:
        A relative-path manifest for source and generated artifacts.

    Raises:
        RuntimeError: An example changes or omits its result summary/figures.
        subprocess.CalledProcessError: A gallery script exits unsuccessfully.
        subprocess.TimeoutExpired: A gallery script exceeds its time budget.
    """
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for slug, title, filename, description in EXAMPLES:
        source_path = root / "scripts" / filename
        source = source_path.read_text()
        directory = destination / slug
        directory.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        (directory / filename).write_text(source)
        try:
            completed = subprocess.run(
                [sys.executable, str(source_path), "--output-dir", str(directory)],
                cwd=directory,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            _process_logs(directory, error.stdout, error.stderr)
            raise
        _process_logs(directory, completed.stdout, completed.stderr)
        if source_path.read_text() != source:
            raise RuntimeError(f"Example source changed while executing: {filename}")
        if not (directory / "summary.json").is_file():
            raise RuntimeError(f"Example produced no result summary: {filename}")
        summary = json.loads((directory / "summary.json").read_text())
        figures = sorted(path.name for path in directory.glob("*.png"))
        if not figures:
            raise RuntimeError(f"Example produced no figures: {filename}")
        scope = (
            "This manufactured example checks a numerical stopping endpoint against a larger-cap fit. Its Normal-approximation interval counts are descriptive for one table, not calibration evidence."
            if slug == "uncertainty"
            else "This public-data teaching example retains natural missingness and separately withholds observed numerical cells. It compares one declared workflow, not biological conclusions, general method rankings or calibrated uncertainty."
            if slug == "penguins"
            else "These synthetic examples run at most eight fit iterations. They demonstrate API behavior; they do not establish posterior convergence, calibration or a recommended capacity."
        )
        artifacts = sorted(
            path.name
            for path in directory.iterdir()
            if path.suffix in {".npz", ".pdf", ".csv"}
            or path.name in {"raw-cv-records.txt", "endpoint-changes.txt"}
        )
        page = [
            f"# {title}",
            description,
            scope,
            f"This example uses the 0.5 API with the `plot` extra. From a matching source checkout, install `python -m pip install '.[plot]'`, then run `python scripts/{filename} --output-dir outputs`. The downloaded source can also run directly against that installed 0.5 build.",
            f"[Download this standalone source]({filename}).",
            "## Output",
            f"```text\n{completed.stdout.rstrip()}\n```",
        ]
        if slug == "penguins":
            page.extend([
                "Download penguins.csv below beside the standalone source before running it. Dataset provenance, licensing and interpretation are explained in the [real-data tutorial](../../tutorials/palmer-penguins.md)."
            ])
        if artifacts:
            page.extend([
                "## Native arrays and figure download",
                *(f"[Download {name}]({name})" for name in artifacts),
            ])
        if summary.get("records"):
            page.extend(["## Candidate records", _record_table(summary["records"])])
        page.extend(
            f"![{title}: {figure.removesuffix('.png')}]({figure})" for figure in figures
        )
        page.extend(["## Executed source", f"```python\n{source.rstrip()}\n```"])
        (directory / "index.md").write_text("\n\n".join(page) + "\n")
        manifest.append({
            "slug": slug,
            "script": filename,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "figures": figures,
            "artifacts": {
                name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name in artifacts
            },
            "summary": summary,
        })
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return manifest


def _process_logs(directory, stdout, stderr):
    for name, value in (("stdout", stdout), ("stderr", stderr)):
        text = value.decode(errors="replace") if isinstance(value, bytes) else value
        (directory / f"{name}.txt").write_text(text or "")


def build_gallery(root, destination):
    """Execute in fresh storage before replacing previous successful output.

    Returns:
        The manifest for this successful execution.
    """
    destination.mkdir(parents=True, exist_ok=True)
    generated = Path(mkdtemp(prefix="vbpca-gallery-build-"))
    try:
        manifest = _execute_gallery(root, generated)
        for record in manifest:
            target = destination / record["slug"]
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(generated / record["slug"], target)
        shutil.copyfile(generated / "manifest.json", destination / "manifest.json")
    except Exception as error:
        failure_root = root / "results" / "gallery-failures"
        try:
            failure_root.mkdir(parents=True, exist_ok=True)
            retained = Path(shutil.move(str(generated), failure_root / generated.name))
            (retained / "failure.txt").write_text(f"{type(error).__name__}: {error}\n")
            error.add_note(
                f"Failed gallery source, outputs and logs retained at {retained}"
            )
        except OSError as retention_error:
            error.add_note(
                f"Failed staging remains at {generated}; retention error: {retention_error}"
            )
        raise
    shutil.rmtree(generated)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build_gallery(Path(__file__).resolve().parents[1], args.output_dir.resolve())
