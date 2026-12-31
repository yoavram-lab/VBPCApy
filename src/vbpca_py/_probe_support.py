"""Shared training-support reservation for cellwise validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from ._sparsity import narrow_indices

if TYPE_CHECKING:
    from ._types import BoolArray, IndexArray


def _training_support_backbone(
    obs_rows: IndexArray,
    obs_cols: IndexArray,
    *,
    n_rows: int,
    n_cols: int,
    rng: np.random.Generator,
) -> BoolArray:
    """Reserve a minimum edge cover of non-empty rows and columns.

    The returned boolean vector indexes the observed-entry arrays. Reserved
    entries remain in every training fold. A maximum bipartite matching is
    extended to an edge cover, which guarantees support without a retry loop
    and leaves as many observations as possible eligible for validation.
    Random row and column permutations avoid systematic tie preference.

    Returns:
        Boolean vector marking the permanent training-support backbone.

    Raises:
        ValueError: If the observed row and column index shapes differ.
    """
    if obs_rows.shape != obs_cols.shape:
        msg = "observed row and column index arrays must have matching shapes"
        raise ValueError(msg)
    support = np.zeros(len(obs_rows), dtype=bool)
    if len(obs_rows) == 0:
        return support

    row_order = rng.permutation(n_rows)
    col_order = rng.permutation(n_cols)
    row_position = np.empty(n_rows, dtype=int)
    col_position = np.empty(n_cols, dtype=int)
    row_position[row_order] = np.arange(n_rows)
    col_position[col_order] = np.arange(n_cols)
    graph = narrow_indices(
        sp.csr_array(
            (
                np.ones(len(obs_rows), dtype=np.int8),
                (row_position[obs_rows], col_position[obs_cols]),
            ),
            shape=(n_rows, n_cols),
        )
    )
    matched_columns = sp.csgraph.maximum_bipartite_matching(graph, perm_type="column")
    edge_index = {
        (int(row), int(column)): index
        for index, (row, column) in enumerate(zip(obs_rows, obs_cols, strict=True))
    }
    for permuted_row, permuted_column in enumerate(matched_columns):
        if permuted_column >= 0:
            row = int(row_order[permuted_row])
            column = int(col_order[permuted_column])
            support[edge_index[row, column]] = True

    row_covered = np.bincount(obs_rows[support], minlength=n_rows) > 0
    col_covered = np.bincount(obs_cols[support], minlength=n_cols) > 0
    row_counts = np.bincount(obs_rows, minlength=n_rows)
    col_counts = np.bincount(obs_cols, minlength=n_cols)
    uncovered = np.flatnonzero((row_counts > 0) & ~row_covered)
    for row in rng.permutation(uncovered).tolist():
        candidates = np.flatnonzero(obs_rows == row)
        support[int(rng.choice(candidates))] = True
    col_covered = np.bincount(obs_cols[support], minlength=n_cols) > 0
    uncovered = np.flatnonzero((col_counts > 0) & ~col_covered)
    for column in rng.permutation(uncovered).tolist():
        candidates = np.flatnonzero(obs_cols == column)
        support[int(rng.choice(candidates))] = True
    return support
