"""Covariances that share one array are read without copies."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from vbpca_py import _rotate
from vbpca_py._rotate import RotateParams, rotate_to_pca, stack_covariances
from vbpca_py.rotate_update_kernels import congruence_transform_stack, shared_stack


def _general_stack() -> np.ndarray:
    """Give matrices that are not symmetric, so that a transposed one differs."""
    return np.random.default_rng(4).normal(size=(5, 3, 3))


def _stack(count: int = 5, rank: int = 3) -> np.ndarray:
    factors = np.random.default_rng(4).normal(size=(count, rank, rank))
    return factors @ factors.transpose(0, 2, 1)


def test_rows_of_one_array_are_not_copied() -> None:
    """The array is found from its rows, and nothing holds it longer than needed."""
    stack = _stack()
    rows = list(stack)
    references = sys.getrefcount(stack)

    assert stack_covariances(rows) is stack
    assert sys.getrefcount(stack) == references


@pytest.mark.parametrize(
    "change",
    [
        lambda s: [s[1], s[0], *s[2:]],
        lambda s: [s[0], s[0], *s[2:]],
        lambda s: list(s[:-1]),
        lambda s: list(s[1:]),
        lambda s: [*s, s[0]],
        lambda s: [*s[:-1], s[-1].copy()],
        lambda s: [*s[:-1], s[-1].T],
        lambda s: [c.T for c in s],
        lambda s: [c[::-1] for c in s],
        lambda s: [c[:2, :2] for c in s],
        lambda s: list(s.transpose(0, 2, 1)),
        lambda s: list(np.asfortranarray(s)),
        lambda s: list(s.astype(np.float32)),
        lambda s: list(s.astype(">f8")),
        lambda s: [c.copy() for c in s],
        lambda s: [c.tolist() for c in s],
        lambda s: [s[0], *(c.tolist() for c in s[1:])],
        tuple,
    ],
)
def test_other_sequences_are_stacked(change: object) -> None:
    """Order, selection, layout and type of the matrices are respected."""
    covariances = change(_general_stack())  # type: ignore[operator]
    expected = np.array([np.array(c, dtype=float) for c in covariances])

    result = stack_covariances(covariances)

    assert result.dtype == np.dtype(float)
    np.testing.assert_array_equal(result, expected)


def test_no_shared_array_for_an_empty_list() -> None:
    """There is no array to find."""
    assert shared_stack([]) is None
    assert shared_stack([None]) is None


@pytest.mark.parametrize("rank", [1, 7, 24])
def test_threads_do_not_change_the_transform(rank: int) -> None:
    """Each matrix is transformed alone."""
    stack = _stack(200, rank)
    left = np.random.default_rng(1).normal(size=(rank, rank))
    expected = congruence_transform_stack(stack, left, left.T, 1)

    for num_cpu in (0, 2, 5, 500):
        result = congruence_transform_stack(stack, left, left.T, num_cpu)
        np.testing.assert_array_equal(result, expected)
    np.testing.assert_allclose(expected, left @ stack @ left.T, rtol=1e-9, atol=1e-9)


def test_rotation_keeps_the_given_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another holder of the covariances does not see the rotation."""
    rng = np.random.default_rng(2)
    stack = _stack(8)
    before = stack.copy()
    used: list[bool] = []
    original = _rotate.stack_covariances

    def record(covariances: list[np.ndarray]) -> np.ndarray:
        result = original(covariances)
        used.append(result is stack)
        return result

    monkeypatch.setattr(_rotate, "stack_covariances", record)
    rotated = rotate_to_pca(
        rng.normal(size=(4, 3)),
        rng.normal(size=(3, 8)),
        RotateParams(score_covariances=list(stack), num_cpu=2),
    )[4]

    assert used == [True, True]
    np.testing.assert_array_equal(stack, before)
    assert not np.allclose(rotated[0], before[0])
