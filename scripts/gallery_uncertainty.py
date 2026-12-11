"""Inspect variational uncertainty on a manufactured incomplete table."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from vbpca_py import VBPCA


def _retain_fit(model, output_dir, label):
    arrays = {
        name: value
        for name in (
            "reconstruction_",
            "variance_",
            "predictive_variance_",
            "scores_",
            "components_",
            "mean_",
        )
        if (value := getattr(model, name)) is not None
    }
    np.savez(
        output_dir / f"{label}.npz", noise_variance=model.noise_variance_, **arrays
    )
    (output_dir / f"{label}.json").write_text(
        json.dumps(
            {
                "iterations": model.n_iter_,
                "converged": bool(model.converged_),
                "convergence_reason": model.convergence_reason_,
                "noise_variance": float(model.noise_variance_)
                if np.isfinite(model.noise_variance_)
                else None,
                "noise_variance_status": repr(model.noise_variance_),
                "retained_arrays": list(arrays),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _diagnostics(model):
    arrays = (model.reconstruction_, model.variance_, model.predictive_variance_)
    if any(array is None for array in arrays):
        raise RuntimeError("This example requires the public fit diagnostics")
    if not all(np.isfinite(array).all() for array in arrays):
        raise RuntimeError("Reconstruction and both variances must be finite")
    if any(np.any(array < 0) for array in arrays[1:]):
        raise RuntimeError("Both returned variances must be nonnegative")
    if not np.isfinite(model.noise_variance_) or model.noise_variance_ < 0:
        raise RuntimeError("The fitted noise variance must be finite/nonnegative")
    return arrays


def _relative_change(actual, reference):
    denominator = np.linalg.norm(reference)
    numerator = np.linalg.norm(actual - reference)
    if not np.isfinite([numerator, denominator]).all() or denominator <= 0:
        raise RuntimeError("The relative endpoint change is undefined/nonfinite")
    change = float(numerator / denominator)
    if not np.isfinite(change):
        raise RuntimeError("The relative endpoint change must be finite")
    return change


def run_example(output_dir):
    """Retain a fixed example, including its numerical and coverage checks.

    Returns:
        Numerical stopping, larger-cap comparisons and descriptive coverage counts.

    Raises:
        RuntimeError: Required diagnostics, numerical stopping or the planned
            larger-cap stability check fail. Failed interval coverage does not
            cause refusal; its complete counts remain in the summary.
    """
    generator = np.random.default_rng(811)
    loadings = generator.normal(size=(2, 6))
    signal = generator.normal(size=(80, 2)) @ loadings
    values = signal + 0.3 * generator.normal(size=signal.shape)
    observed = np.ones(values.shape, dtype=bool)
    heldout_columns = np.random.default_rng(812).integers(0, 6, size=80)
    observed[np.arange(80), heldout_columns] = False
    training = np.where(observed, values, np.nan)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "inputs.npz",
        training=training,
        observed=observed,
        signal=signal,
        values=values,
    )
    disabled = dict.fromkeys(
        ["angle", "earlystop", "rms_plateau", "cost", "composite", "slowing_down"],
        False,
    )
    settings = {
        "n_components": 2,
        "niter_broadprior": 50,
        "random_state": 19,
        "verbose": 0,
        "num_cpu": 1,
        "runtime_tuning": "off",
        "rmsstop": [100, 1e-8, 1e-8],
    }
    model = VBPCA(
        **settings,
        maxiters=2000,
        convergence_criteria={**disabled, "rms_plateau": True},
    ).fit(training)
    _retain_fit(model, output_dir, "primary-fit")
    reference = VBPCA(
        **settings,
        maxiters=4000,
        convergence_criteria=disabled,
    ).fit(training)
    _retain_fit(reference, output_dir, "reference-fit")
    reconstruction, variance, predictive_variance = _diagnostics(model)
    ref_mean, _, ref_predictive_variance = _diagnostics(reference)
    if not model.converged_:
        raise RuntimeError("The planned numerical stopping criterion was not met")
    np.testing.assert_allclose(predictive_variance, variance + model.noise_variance_)
    relative_mean_change = _relative_change(reconstruction, ref_mean)
    relative_variance_change = _relative_change(
        predictive_variance, ref_predictive_variance
    )
    quantile = NormalDist().inv_cdf(0.975)
    reconstruction_radius = quantile * np.sqrt(variance)
    predictive_radius = quantile * np.sqrt(predictive_variance)
    hidden = ~observed
    signal_covered = np.abs(signal - reconstruction) <= reconstruction_radius
    values_covered = np.abs(values - reconstruction) <= predictive_radius
    new_values = generator.normal(size=(3, 2)) @ loadings
    new_values += 0.3 * generator.normal(size=new_values.shape)
    new_values[0, 0] = np.nan
    new_values[2] = np.nan
    posterior = model.transform_posterior(new_values)
    np.savez(
        output_dir / "new-rows.npz",
        values=new_values,
        means=posterior.mean,
        covariance=posterior.covariance,
    )
    if (
        not np.isfinite(posterior.mean).all()
        or not np.isfinite(posterior.covariance).all()
    ):
        raise RuntimeError("Conditional projection moments must be finite")
    np.testing.assert_allclose(posterior.mean[2], np.zeros(2))
    np.testing.assert_allclose(posterior.covariance[2], np.eye(2))
    conditional_training = model.transform(training)
    summary = {
        "training_shape": list(training.shape),
        "heldout_cells": int(hidden.sum()),
        "convergence_reason": model.convergence_reason_,
        "iterations": model.n_iter_,
        "reference_iterations": reference.n_iter_,
        "relative_mean_change": relative_mean_change,
        "relative_predictive_variance_change": relative_variance_change,
        "signal_interval_covered": int(signal_covered[hidden].sum()),
        "observation_interval_covered": int(values_covered[hidden].sum()),
        "nominal_interval_mass": 0.95,
        "fitted_noise_variance": model.noise_variance_,
        "maximum_joint_conditional_score_difference": float(
            np.max(np.abs(model.scores_ - conditional_training))
        ),
        "new_mean_shape": list(posterior.mean.shape),
        "new_covariance_shape": list(posterior.covariance.shape),
        "empty_row_mean": posterior.mean[2].tolist(),
        "empty_row_covariance": posterior.covariance[2].tolist(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    # Retain every planned numerical result before evaluating the stability gate.
    np.savez(
        output_dir / "arrays.npz",
        training=training,
        observed=observed,
        signal=signal,
        values=values,
        reconstruction=reconstruction,
        variance=variance,
        predictive_variance=predictive_variance,
        reconstruction_radius=reconstruction_radius,
        predictive_radius=predictive_radius,
        reference_reconstruction=reference.reconstruction_,
        reference_predictive_variance=reference.predictive_variance_,
        joint_scores=model.scores_,
        conditional_scores=conditional_training,
        new_values=new_values,
        new_means=posterior.mean,
        new_covariance=posterior.covariance,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if relative_mean_change > 0.01 or relative_variance_change > 0.01:
        raise RuntimeError(
            "Planned larger-cap comparison changed means/variances by more than 1%; inspect retained results"
        )
    import matplotlib.pyplot as plt

    # Show the first 16 withheld cells in row order; no selection by their errors.
    cells = np.flatnonzero(hidden)[:16]
    mean = reconstruction.ravel()[cells]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    positions = np.arange(len(cells))
    ax.errorbar(
        positions,
        mean,
        yerr=predictive_radius.ravel()[cells],
        fmt="none",
        ecolor="#777777",
        capsize=4,
        label="Observation interval",
    )
    ax.errorbar(
        positions,
        mean,
        yerr=reconstruction_radius.ravel()[cells],
        fmt="o",
        color="#0072B2",
        capsize=2,
        label="Reconstruction interval",
    )
    ax.scatter(
        positions,
        values.ravel()[cells],
        marker="x",
        color="black",
        label="Withheld observation",
    )
    ax.scatter(
        positions,
        signal.ravel()[cells],
        marker="+",
        color="#D55E00",
        label="Generating signal",
    )
    ax.set(
        xlabel="Withheld cell, in row order (first 16)", ylabel="Value (input units)"
    )
    ax.set_title(
        f"Held-out coverage: observations {summary['observation_interval_covered']}/80; "
        f"generating signal {summary['signal_interval_covered']}/80",
        fontsize=10,
    )
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "uncertainty.png", dpi=150)
    fig.savefig(output_dir / "uncertainty.pdf")
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run_example(parser.parse_args().output_dir)
