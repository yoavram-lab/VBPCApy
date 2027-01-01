"""Sparse results are arrays for array input and matrices otherwise."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import (
    VBPCA,
    AutoEncoder,
    FactorialVBPCA,
    MissingAwareMinMaxScaler,
    MissingAwareSparseOneHotEncoder,
    MissingAwareStandardScaler,
    ObservationMasker,
    _pca_full,
    make_xprobe_mask,
    select_n_components,
)
from vbpca_py._pca_full import pca_full
from vbpca_py._sparsity import to_csr

MATRICES = [sp.csr_matrix, sp.csc_matrix]
ARRAYS = [sp.csr_array, sp.csc_array]
FAST = {"maxiters": 6, "niter_broadprior": 2, "random_state": 0}
SETTINGS = {**FAST, "num_cpu": 1, "runtime_tuning": "off"}


def _coo(seed=0, shape=(40, 6)):
    rng = np.random.default_rng(seed)
    rows, columns = np.nonzero(rng.random(shape) < 0.6)
    values = rng.integers(0, 3, rows.size).astype(float)
    return sp.coo_array((values, (rows, columns)), shape=shape)


def _assert_kind(result, is_array):
    assert sp.issparse(result)
    assert result.format == "csr"
    assert isinstance(result, sp.sparray) is is_array


@pytest.mark.parametrize("convert", MATRICES + ARRAYS)
@pytest.mark.parametrize(
    "transformer",
    [
        MissingAwareSparseOneHotEncoder(),
        MissingAwareStandardScaler(),
        MissingAwareMinMaxScaler(),
        AutoEncoder(),
    ],
    ids=lambda transformer: type(transformer).__name__,
)
def test_transformers_keep_the_kind(transformer, convert):
    x = convert(_coo())
    encoded = transformer.fit_transform(x)
    decoded = transformer.inverse_transform(encoded)
    _assert_kind(encoded, convert in ARRAYS)
    _assert_kind(decoded, convert in ARRAYS)
    reference = transformer.fit_transform(sp.csr_matrix(_coo()))
    np.testing.assert_array_equal(encoded.toarray(), reference.toarray())
    np.testing.assert_allclose(decoded.toarray(), _coo().toarray(), atol=1e-12)


@pytest.mark.parametrize("convert", MATRICES + ARRAYS)
def test_masker_and_probe_keep_the_kind(convert):
    x = convert(_coo())
    _assert_kind(ObservationMasker().fit_transform(x), convert in ARRAYS)
    for part in make_xprobe_mask(x, rng=np.random.default_rng(0)):
        _assert_kind(part, convert in ARRAYS)


def test_dense_input_gives_a_matrix():
    encoded = MissingAwareSparseOneHotEncoder().fit_transform(np.array([[1.0], [2.0]]))
    _assert_kind(encoded, is_array=False)


@pytest.mark.parametrize("mask_kind", [None, sp.csr_matrix, sp.csr_array])
def test_fits_do_not_depend_on_the_kind(mask_kind):
    x = _coo()
    pattern = sp.coo_array((np.ones(x.nnz), (x.row, x.col)), shape=x.shape)
    mask = None if mask_kind is None else mask_kind(pattern)
    for model in (VBPCA(2, **SETTINGS), FactorialVBPCA(2, **FAST)):
        expected = model.fit(sp.csr_matrix(x)).components_.copy()
        for convert in MATRICES + ARRAYS:
            actual = model.fit(convert(x), mask=mask).components_
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("compat_mode", ["modern", "strict_legacy"])
@pytest.mark.parametrize("probe", [False, True])
def test_low_level_fit_accepts_arrays(compat_mode, probe):
    x = _coo().T
    results = []
    for convert in (sp.csr_matrix, sp.csr_array, sp.csc_array):
        options = {**SETTINGS, "compat_mode": compat_mode}
        if probe:
            data, held_out = make_xprobe_mask(convert(x), rng=np.random.default_rng(1))
            options["xprobe"] = convert(held_out)
        else:
            data = x
            pattern = (np.ones(x.nnz), (x.row, x.col))
            options["mask"] = convert(sp.coo_array(pattern, shape=x.shape))
        results.append(pca_full(convert(data), 2, **options))
    for result in results[1:]:
        np.testing.assert_array_equal(result["A"], results[0]["A"])


def test_selection_accepts_arrays():
    best = [
        select_n_components(convert(_coo()), components=[1, 2], **SETTINGS)[0]
        for convert in (sp.csr_matrix, sp.csr_array)
    ]
    assert best[0] == best[1]


def _wide_indices(x):
    """Return a CSR array with 64-bit positions, as NumPy coordinates give."""
    wide = sp.csr_array(x)
    wide.indices = wide.indices.astype(np.int64)
    wide.indptr = wide.indptr.astype(np.int64)
    return wide


@pytest.mark.parametrize("convert", [sp.csr_matrix, sp.csr_array, _wide_indices])
def test_results_store_32_bit_positions(convert):
    x = convert(_coo())
    encoder = MissingAwareSparseOneHotEncoder()
    encoded = encoder.fit_transform(x)
    results = [
        encoded,
        encoder.inverse_transform(encoded),
        MissingAwareStandardScaler().fit_transform(x),
        ObservationMasker().fit_transform(x),
        *make_xprobe_mask(x, rng=np.random.default_rng(0)),
    ]
    for result in results:
        assert result.indices.dtype == np.int32
        assert result.indptr.dtype == np.int32


def test_narrowing_leaves_the_input_alone():
    x = _wide_indices(_coo())
    narrowed = to_csr(x)
    assert narrowed.indices.dtype == np.int32
    assert narrowed.data is x.data or np.shares_memory(narrowed.data, x.data)
    assert x.indices.dtype == np.int64
    assert x.indptr.dtype == np.int64


@pytest.mark.parametrize("fraction", [0.0, 0.1])
def test_solver_receives_32_bit_positions(monkeypatch, fraction):
    seen = []
    original = _pca_full._initialize_model

    def record(*, prepared, **kwargs):
        seen.extend(
            matrix
            for matrix in (prepared.x_data, prepared.x_probe, prepared.mask)
            if sp.issparse(matrix)
        )
        return original(prepared=prepared, **kwargs)

    monkeypatch.setattr(_pca_full, "_initialize_model", record)
    VBPCA(2, xprobe_fraction=fraction, **SETTINGS).fit(_wide_indices(_coo()))
    assert len(seen) == (3 if fraction else 2)
    assert all(matrix.indices.dtype == np.int32 for matrix in seen)
