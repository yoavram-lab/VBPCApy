"""Core package for the variational Bayesian PCA implementation."""

from importlib.metadata import version
from typing import TYPE_CHECKING as _TYPE_CHECKING

from vbpca_py._deprecated import (  # noqa: F401 - PEP 562 module attribute hook
    module_getattr as __getattr__,
)
from vbpca_py._fit_record import DEFAULT_CRITERION_ORDER, StartingValues
from vbpca_py._missing import make_xprobe_mask
from vbpca_py._projection import ProjectionPosterior
from vbpca_py.configuration import PCAOptions
from vbpca_py.defaults import recommend_config
from vbpca_py.encoding import EncodedVariable, EncodingSchema
from vbpca_py.estimators import VBPCA
from vbpca_py.factorial import FactorialVBPCA
from vbpca_py.masking import ObservationMasker
from vbpca_py.model_selection import (
    RANK_ZERO_SELECTION_SUPPORTED,
    CVConfig,
    SelectionConfig,
    cross_validate_components,
    select_n_components,
)
from vbpca_py.preprocessing import (
    AutoEncoder,
    DataReport,
    MissingAwareLogTransformer,
    MissingAwareMinMaxScaler,
    MissingAwareOneHotEncoder,
    MissingAwareOrdinalEncoder,
    MissingAwarePowerTransformer,
    MissingAwareSparseOneHotEncoder,
    MissingAwareStandardScaler,
    MissingAwareWinsorizer,
    check_data,
)
from vbpca_py.raw_model_selection import (
    PreprocessedFold,
    cross_validate_raw_components,
    prepare_raw_cv_folds,
)
from vbpca_py.results import (
    CovarianceResult,
    HyperparameterResult,
    LearningCurve,
    PCAResult,
    PosteriorCovariances,
)

if _TYPE_CHECKING:
    from vbpca_py.results import (
        Float64Array as Float64Array,
    )
    from vbpca_py.results import (
        IndexArray as IndexArray,
    )
    from vbpca_py.results import (
        NumericTraceKey as NumericTraceKey,
    )
    from vbpca_py.results import (
        PhaseTimingKey as PhaseTimingKey,
    )

__all__ = [
    "DEFAULT_CRITERION_ORDER",
    "RANK_ZERO_SELECTION_SUPPORTED",
    "VBPCA",
    "AutoEncoder",
    "CVConfig",
    "CovarianceResult",
    "DataReport",
    "EncodedVariable",
    "EncodingSchema",
    "FactorialVBPCA",
    "Float64Array",
    "HyperparameterResult",
    "IndexArray",
    "LearningCurve",
    "MissingAwareLogTransformer",
    "MissingAwareMinMaxScaler",
    "MissingAwareOneHotEncoder",
    "MissingAwareOrdinalEncoder",
    "MissingAwarePowerTransformer",
    "MissingAwareSparseOneHotEncoder",
    "MissingAwareStandardScaler",
    "MissingAwareWinsorizer",
    "NumericTraceKey",
    "ObservationMasker",
    "PCAOptions",
    "PCAResult",
    "PhaseTimingKey",
    "PosteriorCovariances",
    "PreprocessedFold",
    "ProjectionPosterior",
    "SelectionConfig",
    "StartingValues",
    "check_data",
    "cross_validate_components",
    "cross_validate_raw_components",
    "make_xprobe_mask",
    "prepare_raw_cv_folds",
    "recommend_config",
    "select_n_components",
]

__version__ = version("vbpca_py")
