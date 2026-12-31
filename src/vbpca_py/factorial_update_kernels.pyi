import numpy as np
import numpy.typing as npt

def sweep(
    indptr: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    data: npt.NDArray[np.float64],
    other_mean: npt.NDArray[np.float64],
    other_var: npt.NDArray[np.float64],
    precision: npt.NDArray[np.float64],
    offset_row: npt.NDArray[np.float64],
    offset_other: npt.NDArray[np.float64],
    noise: float,
    mean: npt.NDArray[np.float64],
    var: npt.NDArray[np.float64],
    num_cpu: int = ...,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
]: ...
