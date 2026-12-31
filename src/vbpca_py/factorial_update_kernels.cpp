// Coordinate updates for the fully factorial posterior (VBPCAd) of
// Ilin and Raiko (2010), Section 6.3 and Appendix D.
//
// One call updates every row of one factor given the other factor. Rows are
// independent, so the result does not depend on the number of threads.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "thread_limits.h"
#include "thread_workers.h"

namespace py = pybind11;

namespace {

using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Output = py::array_t<double, py::array::c_style>;

struct Problem {
    const std::int64_t *indptr;
    const std::int64_t *indices;
    const double *data;
    const double *other_mean;
    const double *other_var;
    const double *precision;
    const double *offset_row;
    const double *offset_other;
    double noise;
    std::int64_t n_rank;
    double *mean;
    double *var;
    double *squared;
    double *spread;
    std::int64_t *count;
    double *residual_sum;
};

// Update the row's components one at a time. Each step minimizes the objective
// exactly in that mean and variance, so the objective never increases.
void update_row(const Problem &p, std::int64_t row, std::vector<double> &residual) {
    const std::int64_t start = p.indptr[row];
    const std::int64_t n_obs = p.indptr[row + 1] - start;
    const std::int64_t rank = p.n_rank;
    const std::int64_t *columns = p.indices + start;
    double *mean = p.mean + row * rank;
    double *var = p.var + row * rank;
    residual.resize(static_cast<std::size_t>(n_obs));
    double *error = residual.data();
    for (std::int64_t n = 0; n < n_obs; ++n) {
        const double *z = p.other_mean + columns[n] * rank;
        double value = p.data[start + n] - p.offset_row[row] - p.offset_other[columns[n]];
        for (std::int64_t k = 0; k < rank; ++k) value -= mean[k] * z[k];
        error[n] = value;
    }
    // Expected squared error due to posterior uncertainty.
    double spread = 0.0;
    for (std::int64_t k = 0; k < rank; ++k) {
        double energy = 0.0;
        double uncertainty = 0.0;
        double cross = 0.0;
        for (std::int64_t n = 0; n < n_obs; ++n) {
            const double z = p.other_mean[columns[n] * rank + k];
            energy += z * z;
            uncertainty += p.other_var[columns[n] * rank + k];
            cross += error[n] * z;
        }
        const double denominator = p.noise * p.precision[k] + energy + uncertainty;
        const double updated =
            denominator > 0.0 ? (cross + mean[k] * energy) / denominator : 0.0;
        const double step = updated - mean[k];
        if (step != 0.0) {
            for (std::int64_t n = 0; n < n_obs; ++n)
                error[n] -= step * p.other_mean[columns[n] * rank + k];
        }
        mean[k] = updated;
        var[k] = denominator > 0.0 ? p.noise / denominator : 0.0;
        spread += var[k] * (energy + uncertainty) + mean[k] * mean[k] * uncertainty;
    }
    double squared = 0.0;
    double total = 0.0;
    for (std::int64_t n = 0; n < n_obs; ++n) {
        squared += error[n] * error[n];
        total += error[n];
    }
    p.squared[row] = squared;
    p.spread[row] = spread;
    p.count[row] = n_obs;
    p.residual_sum[row] = total;
}

void require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}

py::tuple sweep(Index indptr, Index indices, Input data, Input other_mean, Input other_var,
                Input precision, Input offset_row, Input offset_other, double noise, Output mean, Output var,
                int num_cpu) {
    require(indptr.ndim() == 1 && indptr.size() >= 1, "indptr must be 1-D and nonempty");
    require(indices.ndim() == 1 && data.ndim() == 1 && indices.size() == data.size(),
            "indices and data must be 1-D with equal length");
    require(mean.ndim() == 2 && var.ndim() == 2 && other_mean.ndim() == 2 && other_var.ndim() == 2,
            "factors must be 2-D");
    const std::int64_t n_rows = indptr.size() - 1;
    require(n_rows <= 2147483647, "at most 2147483647 rows are supported");
    const std::int64_t rank = mean.shape(1);
    const std::int64_t n_cols = other_mean.shape(0);
    require(mean.shape(0) == n_rows && var.shape(0) == n_rows && var.shape(1) == rank &&
                other_mean.shape(1) == rank && other_var.shape(0) == n_cols &&
                other_var.shape(1) == rank && precision.size() == rank &&
                offset_row.size() == n_rows && offset_other.size() == n_cols,
            "factor shapes are inconsistent");
    const std::int64_t *pointers = indptr.data();
    require(pointers[0] == 0 && pointers[n_rows] == data.size(), "indptr must span the data");
    for (std::int64_t i = 0; i < n_rows; ++i)
        require(pointers[i] <= pointers[i + 1], "indptr must be nondecreasing");
    const std::int64_t *columns = indices.data();
    for (std::int64_t n = 0; n < indices.size(); ++n)
        require(columns[n] >= 0 && columns[n] < n_cols, "indices are out of range");

    Output squared(n_rows);
    Output spread(n_rows);
    py::array_t<std::int64_t> count(n_rows);
    Output residual_sum(n_rows);
    const Problem problem{pointers, columns, data.data(), other_mean.data(), other_var.data(),
                          precision.data(), offset_row.data(), offset_other.data(), noise, rank, mean.mutable_data(),
                          var.mutable_data(), squared.mutable_data(), spread.mutable_data(),
                          count.mutable_data(), residual_sum.mutable_data()};
    const int items = static_cast<int>(n_rows);
    const std::int64_t work = static_cast<std::int64_t>(data.size()) * std::max<std::int64_t>(rank, 1);
    int threads = vbpca_threads::resolve_thread_count(num_cpu, items);
    if (!vbpca_threads::has_thread_override(num_cpu))
        threads = static_cast<int>(std::min<std::int64_t>(threads, std::max<std::int64_t>(1, work / 80000)));
    {
        py::gil_scoped_release release;
        vbpca_threads::parallel_ranges(items, threads, [&](int begin, int end) {
            std::vector<double> residual;
            for (int row = begin; row < end; ++row) update_row(problem, row, residual);
        });
    }
    return py::make_tuple(squared, spread, count, residual_sum);
}

}  // namespace

PYBIND11_MODULE(factorial_update_kernels, m) {
    m.doc() = "Coordinate updates for the fully factorial VB-PCA posterior";
    m.def("sweep", &sweep, py::arg("indptr"), py::arg("indices"), py::arg("data"),
          py::arg("other_mean"), py::arg("other_var"), py::arg("precision"),
          py::arg("offset_row"), py::arg("offset_other"), py::arg("noise"), py::arg("mean").noconvert(),
          py::arg("var").noconvert(), py::arg("num_cpu") = 0,
          "Update one factor in place; return per-row squared residual, posterior "
          "spread, observation count and residual sum");
}
