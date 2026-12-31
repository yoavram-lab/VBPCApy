"""Models saved before a parameter existed can still be used."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from vbpca_py import VBPCA, legacy
from vbpca_py.configuration import PCAOptions


@pytest.mark.parametrize("cls", [VBPCA, legacy.VBPCA])
def test_models_saved_before_angle_rule_keep_the_old_rule(cls):
    x = np.random.default_rng(0).normal(size=(12, 12))
    model = cls(2, maxiters=5, niter_broadprior=2, random_state=0)
    assert pickle.loads(pickle.dumps(model.fit(x))).angle_rule == "auto"
    del model.angle_rule
    restored = pickle.loads(pickle.dumps(model))
    assert "angle_rule='subspace'" in repr(restored)
    assert clone(restored).angle_rule == "subspace"
    restored.fit(x)


def test_options_saved_before_angle_rule_keep_the_old_rule():
    options = PCAOptions(maxiters=7)
    assert pickle.loads(pickle.dumps(options)) == options
    restored = object.__new__(PCAOptions)
    restored.__setstate__(options.__getstate__()[:-1])
    assert restored == PCAOptions(maxiters=7, angle_rule="subspace")
