"""Demonstrate an incomplete public CC0 table without biological inference.

Data: palmerpenguins, source commit8957207b78d6ccd1b4654a9dd9c9041b657478ab.
Creators/citations: https://allisonhorst.github.io/palmerpenguins/ .
Download penguins.csv alongside this source, or run from the source checkout.
"""

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

from vbpca_py import (
    VBPCA,
    AutoEncoder,
    CVConfig,
    check_data,
    cross_validate_raw_components,
)

DATA_SHA256 = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"
COLUMNS = (
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "species",
    "island",
    "sex",
)
LEVELS = (
    None,
    None,
    None,
    None,
    ("Adelie", "Chinstrap", "Gentoo"),
    ("Biscoe", "Dream", "Torgersen"),
    ("female", "male"),
)
DISABLED = dict.fromkeys(
    ["angle", "earlystop", "rms_plateau", "cost", "composite", "slowing_down"], False
)


def make_encoder():
    return AutoEncoder(
        column_types=["continuous"] * 4 + ["categorical"] * 3,
        column_levels=LEVELS,
        continuous_scaler="standard",
        drop="first",
        mean_center_ohe=True,
        block_weighting="equal_variance",
        handle_unknown="raise",
    )


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected result type: {type(value).__name__}")


def _write_json(path, value):
    path.write_text(
        json.dumps(value, default=_json_value, indent=2, allow_nan=False) + "\n"
    )


def _data_path():
    local = Path(__file__).with_name("penguins.csv")
    return (
        local
        if local.is_file()
        else Path(__file__).resolve().parents[1]
        / "examples/data/palmer-penguins/penguins.csv"
    )


def _read_data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("The dataset bytes do not match the pinned upstream CSV")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = np.empty((len(rows), len(COLUMNS)), dtype=object)
    observed = np.zeros(values.shape, dtype=bool)
    for i, row in enumerate(rows):
        for j, column in enumerate(COLUMNS):
            text = row[column]
            observed[i, j] = text != "NA"
            values[i, j] = (
                (float(text) if j < 4 else text) if observed[i, j] else np.nan
            )
    return values, observed


def _retain_fit(model, output_dir, label):
    np.savez(
        output_dir / f"{label}.npz",
        mean=model.reconstruction_,
        variance=model.variance_,
        predictive_variance=model.predictive_variance_,
        components=model.components_,
        scores=model.scores_,
        noise=model.noise_variance_,
    )
    _write_json(
        output_dir / f"{label}.json",
        {
            "iterations": model.n_iter_,
            "converged": bool(model.converged_),
            "reason": model.convergence_reason_,
            "noise": repr(model.noise_variance_),
        },
    )


def run_example(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = _data_path()
    values, naturally_observed = _read_data(data_path)
    shutil.copyfile(data_path, output_dir / "penguins.csv")
    numeric = values[:, :4].astype(float)
    eligible = np.flatnonzero(naturally_observed[:, :4])
    chosen = np.random.default_rng(934).choice(eligible, size=80, replace=False)
    assessment = np.zeros(numeric.shape, dtype=bool)
    assessment.flat[chosen] = True
    training_mask = naturally_observed.copy()
    training_mask[:, :4] &= ~assessment
    training = np.where(training_mask, values, np.nan)
    np.savez(
        output_dir / "inputs.npz",
        numeric=numeric,
        natural_mask=naturally_observed,
        training_mask=training_mask,
        assessment=assessment,
    )
    _write_json(
        output_dir / "plan.json",
        {
            "data_sha256": DATA_SHA256,
            "columns": COLUMNS,
            "assessment_seed": 934,
            "assessment_cells": 80,
            "capacities": [0, 1, 2, 3],
            "folds": 2,
            "cv_seed": 935,
            "cv_fit_seeds": [935, 936],
            "cv_iterations": 200,
            "selection_rule": "one_se",
            "fit_seed": 936,
            "primary_cap": 2000,
            "reference_cap": 4000,
            "refinement_limit": 0.01,
        },
    )
    selected, records, folds = cross_validate_raw_components(
        training,
        encoder_factory=make_encoder,
        components=[0, 1, 2, 3],
        config=CVConfig(n_splits=2, seed=935, metric="prms", selection_rule="one_se"),
        maxiters=200,
        niter_broadprior=0,
        convergence_criteria=DISABLED,
        runtime_tuning="off",
        num_cpu=1,
        verbose=0,
    )
    (output_dir / "raw-cv-records.txt").write_text(repr(records) + "\n")
    cv_records = [
        {key: row[key] for key in ("k", "mean_prms", "se_prms")} for row in records
    ]
    _write_json(output_dir / "cv.json", cv_records)
    for i, fold in enumerate(folds):
        np.savez(
            output_dir / f"fold-{i}.npz", training=fold.training, probe=fold.held_out
        )
    encoder = make_encoder()
    encoded = encoder.fit_transform(training)
    schema = encoder.encoding_schema_
    if schema is None:
        raise RuntimeError("The dense tutorial requires its fitted encoding schema")
    schema.validate(encoded.shape[1], strict_numeric=True)
    _write_json(output_dir / "schema.json", asdict(schema))
    report = check_data(encoded, column_names=encoder.get_feature_names_out())
    _write_json(output_dir / "data-report.json", asdict(report))
    settings = {
        "n_components": selected,
        "niter_broadprior": 50,
        "random_state": 936,
        "rmsstop": [50, 1e-6, 1e-6],
        "num_cpu": 1,
        "runtime_tuning": "off",
        "verbose": 0,
    }
    primary = VBPCA(
        **settings,
        maxiters=2000,
        convergence_criteria={**DISABLED, "rms_plateau": True},
    ).fit(encoded)
    _retain_fit(primary, output_dir, "primary")
    reference = VBPCA(**settings, maxiters=4000, convergence_criteria=DISABLED).fit(
        encoded
    )
    _retain_fit(reference, output_dir, "reference")
    for model in (primary, reference):
        variances = (model.variance_, model.predictive_variance_)
        if any(
            v is None or not np.isfinite(v).all() or np.any(v < 0) for v in variances
        ):
            raise RuntimeError(
                "Both fitted variances must be present, finite and nonnegative"
            )
        if not np.isfinite(model.noise_variance_) or model.noise_variance_ < 0:
            raise RuntimeError("Fitted noise variance must be finite and nonnegative")
        np.testing.assert_allclose(
            model.predictive_variance_, model.variance_ + model.noise_variance_
        )
    if not primary.converged_:
        raise RuntimeError("The planned numerical stopping criterion was not reached")
    endpoints = [
        primary.reconstruction_,
        primary.predictive_variance_,
        reference.reconstruction_,
        reference.predictive_variance_,
    ]
    if not all(array is not None and np.isfinite(array).all() for array in endpoints):
        raise RuntimeError("Nonfinite or absent fitted endpoints")
    changes = [
        float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
        for a, b in zip(endpoints[:2], endpoints[2:], strict=True)
    ]
    (output_dir / "endpoint-changes.txt").write_text(repr(changes) + "\n")
    if not np.isfinite(changes).all() or max(changes) > 0.01:
        raise RuntimeError(f"The planned longer-fit comparison failed: {changes}")
    decoded = encoder.inverse_transform(primary.reconstruction_)[:, :4].astype(float)
    variance = np.column_stack([
        primary.predictive_variance_[:, v.columns[0]] / v.weight**2
        for v in schema.variables[:4]
    ])
    if not np.isfinite(variance).all() or np.any(variance < 0):
        raise RuntimeError("Invalid predictive variances in input units")
    filled = SimpleImputer(strategy="mean").fit_transform(encoded)
    pca = PCA(n_components=selected, svd_solver="full").fit(filled)
    imputed_prediction = encoder.inverse_transform(
        pca.inverse_transform(pca.transform(filled))
    )[:, :4].astype(float)
    complete_rows = np.isfinite(encoded).all(axis=1)
    complete_pca = PCA(n_components=selected, svd_solver="full").fit(
        encoded[complete_rows]
    )
    np.savez(
        output_dir / "comparison.npz",
        vb_mean=decoded,
        vb_predictive_variance=variance,
        imputation_pca_mean=imputed_prediction,
        complete_rows=complete_rows,
        complete_pca_components=complete_pca.components_,
    )
    metrics = []
    for j, column in enumerate(COLUMNS[:4]):
        mask = assessment[:, j]
        error = numeric[mask, j] - decoded[mask, j]
        baseline_error = numeric[mask, j] - imputed_prediction[mask, j]
        if not np.isfinite(error).all() or not np.isfinite(baseline_error).all():
            raise RuntimeError(
                "Every planned assessment cell needs a finite prediction"
            )
        metrics.append({
            "variable": column,
            "n": int(mask.sum()),
            "vb_rmse": float(np.sqrt(np.mean(error**2))),
            "imputation_pca_rmse": float(np.sqrt(np.mean(baseline_error**2))),
        })
    summary = {
        "data_sha256": DATA_SHA256,
        "rows": len(values),
        "raw_variables": len(COLUMNS),
        "natural_missing_by_variable": dict(
            zip(COLUMNS, (~naturally_observed).sum(axis=0).tolist(), strict=True)
        ),
        "assessment_cells": int(assessment.sum()),
        "selected_capacity": selected,
        "primary_iterations": primary.n_iter_,
        "primary_stop": primary.convergence_reason_,
        "reference_iterations": reference.n_iter_,
        "relative_endpoint_changes": changes,
        "complete_case_training_rows": int(complete_rows.sum()),
        "complete_case_assessment_score": None,
        "complete_case_score_reason": "PCA cannot project missing-valued assessment rows without another missing-data rule; no score is fabricated.",
        "data_report_warnings": report.warnings,
        "cv_records": cv_records,
        "numeric_assessment": metrics,
    }
    _write_json(output_dir / "summary.json", summary)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].errorbar(
        [x["k"] for x in cv_records],
        [x["mean_prms"] for x in cv_records],
        yerr=[x["se_prms"] for x in cv_records],
        fmt="o-",
        color="#0072B2",
    )
    axes[0].set(
        xlabel="Candidate capacity",
        ylabel="Fold-mean encoded probe RMS",
        title=f"Whole-variable cell CV; selected {selected}",
        xticks=[0, 1, 2, 3],
    )
    j = 3
    rows = np.flatnonzero(assessment[:, j])
    x = np.arange(len(rows))
    axes[1].errorbar(
        x,
        decoded[rows, j],
        yerr=1.96 * np.sqrt(variance[rows, j]),
        fmt="o",
        color="#0072B2",
        label="VB mean ±1.96 predictive SD",
    )
    axes[1].scatter(
        x, numeric[rows, j], marker="x", color="black", label="Withheld observed value"
    )
    axes[1].scatter(
        x,
        imputed_prediction[rows, j],
        marker="s",
        facecolors="none",
        edgecolors="#D55E00",
        label="Mean-imputation + PCA",
    )
    axes[1].set(
        xlabel="Withheld body-mass cell (source-row order)",
        ylabel="Body mass (g)",
        title="Approximate pointwise intervals; no calibration claim",
    )
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "penguins.png", dpi=140)
    fig.savefig(output_dir / "penguins.pdf")
    plt.close(fig)
    print(json.dumps(summary, default=_json_value, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run_example(parser.parse_args().output_dir)
