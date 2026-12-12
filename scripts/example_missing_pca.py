#!/usr/bin/env python
"""Minimal example: VB-PCA on data with missing entries.

Generates a low-rank matrix, masks a fraction of entries as missing,
fits VB-PCA, selects the number of components, and reports reconstruction
quality on the held-out entries.

Pass ``--save DIRECTORY`` to save a labeled reconstruction plot using the
optional plotting extra. Fitting and selection retain their existing defaults.
"""

from __future__ import annotations

import argparse
import logging
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from vbpca_py.legacy import VBPCA, SelectionConfig, select_n_components

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def _save_reconstruction_plot(x_clean, x_hat, observed, directory):
    """Save observed/held-out cell comparisons without refitting the model.

    Returns:
        Path of the saved PNG, replacing that filename if it already exists.
    """
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "reconstruction.png"
    limits = (min(x_clean.min(), x_hat.min()), max(x_clean.max(), x_hat.max()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    try:
        for ax, selected, label, color in zip(
            axes,
            (observed, ~observed),
            ("Observed during fitting", "Held out from fitting"),
            ("#0072B2", "#D55E00"),
            strict=True,
        ):
            ax.scatter(x_clean[selected], x_hat[selected], s=7, alpha=0.3, color=color)
            ax.plot(limits, limits, "k--", linewidth=1, label="Identity")
            ax.set_title(f"{label} (n={np.count_nonzero(selected):,})")
            ax.set_xlabel("Generated value (including noise)")
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_aspect("equal", adjustable="box")
            ax.legend()
        axes[0].set_ylabel("Reconstructed value")
        fig.suptitle("One synthetic missing-data reconstruction")
        fig.tight_layout()
        fig.savefig(destination, dpi=160)
    finally:
        plt.close(fig)
    return destination


def main() -> None:
    """Run a VB-PCA missing-data demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        type=Path,
        metavar="DIRECTORY",
        help="Save reconstruction.png in DIRECTORY (requires the plot extra).",
    )
    args = parser.parse_args()
    if args.save is not None and find_spec("matplotlib") is None:
        parser.error("--save requires Matplotlib: pip install 'vbpca-py[plot]'")
    rng = np.random.default_rng(42)

    # -- generate low-rank data (features × samples) --
    n_features, n_samples, true_rank = 60, 200, 5
    w_true = rng.standard_normal((n_features, true_rank))
    s_true = rng.standard_normal((true_rank, n_samples))
    noise_std = 0.5
    x_clean = w_true @ s_true + noise_std * rng.standard_normal((n_features, n_samples))

    # -- introduce 20 % missing entries --
    missing_rate = 0.20
    mask = rng.random((n_features, n_samples)) > missing_rate  # True = observed
    x_obs = np.where(mask, x_clean, np.nan)

    log.info(
        "Data: %d features × %d samples, true rank = %d, %.0f %% missing",
        n_features,
        n_samples,
        true_rank,
        100 * (1 - mask.mean()),
    )

    # -- select number of components via RMS-based model selection --
    cfg = SelectionConfig(metric="rms", patience=2, max_trials=12)
    best_k, metrics, _trace, _ = select_n_components(
        x_obs, mask=mask, components=range(1, 15), config=cfg, maxiters=200
    )
    log.info("Selected k = %d  (true rank = %d)", best_k, true_rank)
    log.info("  rms = %.4f", metrics["rms"])

    # -- fit final model at chosen rank --
    model = VBPCA(n_components=best_k, maxiters=200)
    model.fit(x_obs, mask=mask)

    # -- evaluate on held-out entries --
    x_hat = model.inverse_transform()
    held_out = ~mask
    rmse_held = float(np.sqrt(np.nanmean((x_hat[held_out] - x_clean[held_out]) ** 2)))
    rmse_obs = float(np.sqrt(np.nanmean((x_hat[mask] - x_clean[mask]) ** 2)))
    log.info(
        "Reconstruction RMSE — observed: %.4f, held-out: %.4f  (noise σ = %.2f)",
        rmse_obs,
        rmse_held,
        noise_std,
    )

    # -- quick check: does the model recover roughly the right structure? --
    ev = model.explained_variance_ratio_
    if ev is not None:
        log.info(
            "Explained variance (top %d components): %s",
            best_k,
            ", ".join(f"{v:.3f}" for v in ev[:best_k]),
        )

    if args.save is not None:
        saved = _save_reconstruction_plot(x_clean, x_hat, mask, args.save)
        log.info("Saved reconstruction plot: %s", saved)

    log.info("Done.")


if __name__ == "__main__":
    main()
