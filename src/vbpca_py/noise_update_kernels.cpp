#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>


#include "symmetric_accumulate.h"
#include "thread_limits.h"
#include "thread_workers.h"
namespace py = pybind11;

namespace {

int resolve_num_threads(int requested, int n_items) {
    return vbpca_threads::resolve_thread_count(requested, n_items);
}

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Observations viewed as runs that share one sample (or one feature).
// ``own`` and ``other`` index latent vectors and covariances; a null covariance
// pointer means that factor has no posterior uncertainty.
struct Grouping {
    const int *own_index;
    const int *other_index;
    const double *own_mean;
    const double *other_mean;
    const double *own_cov;
    const double *other_cov;
    int rank;
};

// Sum over observations of
//   w' C_x w + x' C_w x + trace(C_x C_w).
// Within a run the own covariance C and vector m are constant, so the sum is
//   <C, sum(o o') + sum(O)> + m' sum(O) m
// for the other vectors o and covariances O. Accumulating the two inner sums
// first leaves one vectorizable pass over each other covariance.
double grouped_sum(const Grouping &g, int start, int end) {
    const Eigen::Index rank = g.rank;
    const Eigen::Index size = rank * rank;
    Eigen::MatrixXd outer(rank, rank);
    Eigen::MatrixXd covariance(rank, rank);
    Eigen::MatrixXd gathered;
    double total = 0.0;
    int p = start;
    while (p < end) {
        const Eigen::Index own = g.own_index[p];
        int stop = p + 1;
        while (stop < end && g.own_index[stop] == own) ++stop;
        const Eigen::Index n_run = stop - p;

        if (g.other_cov != nullptr) {
            covariance.setZero();
            for (int q = p; q < stop; ++q) {
                vbpca_linalg::add_covariance(
                    covariance, g.other_cov + g.other_index[q] * size, 1.0);
            }
            covariance.triangularView<Eigen::StrictlyUpper>() = covariance.transpose();
            const Eigen::Map<const Eigen::VectorXd> mean(g.own_mean + own * rank, rank);
            total += mean.dot(covariance * mean);
        }
        if (g.own_cov != nullptr) {
            const Eigen::Map<const Eigen::MatrixXd> cov(g.own_cov + own * size, rank, rank);
            gathered.resize(rank, n_run);
            for (int q = p; q < stop; ++q) {
                gathered.col(q - p) = Eigen::Map<const Eigen::VectorXd>(
                    g.other_mean + g.other_index[q] * rank, rank);
            }
            outer.setZero();
            vbpca_linalg::add_outer_and_mirror(outer, gathered, 1.0);
            total += cov.cwiseProduct(outer).sum();
            if (g.other_cov != nullptr) total += cov.cwiseProduct(covariance).sum();
        }
        p = stop;
    }
    return total;
}

double noise_sxv_sum(
    const py::array_t<int, py::array::c_style | py::array::forcecast> &ix_arr,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &jx_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &loadings_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &scores_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &sv_by_col_arr,
    const py::object &loading_covariances_obj,
    int num_cpu
) {
    const auto ix_buf = ix_arr.request();
    const auto jx_buf = jx_arr.request();
    const auto loadings_buf = loadings_arr.request();
    const auto scores_buf = scores_arr.request();
    const auto sv_buf = sv_by_col_arr.request();

    if (ix_buf.ndim != 1 || jx_buf.ndim != 1) {
        throw std::invalid_argument("ix and jx must be 1-D arrays.");
    }
    if (ix_buf.size != jx_buf.size) {
        throw std::invalid_argument("ix and jx must have the same length.");
    }

    if (loadings_buf.ndim != 2 || scores_buf.ndim != 2 || sv_buf.ndim != 3) {
        throw std::invalid_argument("loadings/scores/sv_by_col dimensions are invalid.");
    }

    const int n_features = static_cast<int>(loadings_buf.shape[0]);
    const int n_components = static_cast<int>(loadings_buf.shape[1]);
    const int n_samples = static_cast<int>(scores_buf.shape[1]);

    if (static_cast<int>(scores_buf.shape[0]) != n_components) {
        throw std::invalid_argument("scores.shape[0] must match loadings.shape[1].");
    }
    if (
        static_cast<int>(sv_buf.shape[0]) != n_samples ||
        static_cast<int>(sv_buf.shape[1]) != n_components ||
        static_cast<int>(sv_buf.shape[2]) != n_components
    ) {
        throw std::invalid_argument("sv_by_col must have shape (n_samples, k, k).");
    }

    const auto *ix_ptr = static_cast<const int *>(ix_buf.ptr);
    const auto *jx_ptr = static_cast<const int *>(jx_buf.ptr);
    const auto *a_ptr = static_cast<const double *>(loadings_buf.ptr);
    const auto *s_ptr = static_cast<const double *>(scores_buf.ptr);
    const auto *sv_ptr = static_cast<const double *>(sv_buf.ptr);

    const int n_obs = static_cast<int>(ix_buf.size);

    py::array_t<double, py::array::c_style | py::array::forcecast> av_arr;
    const double *av_ptr = nullptr;
    if (!loading_covariances_obj.is_none()) {
        av_arr = py::array_t<double, py::array::c_style | py::array::forcecast>(
            loading_covariances_obj
        );
        auto av_buf = av_arr.request();
        if (av_buf.ndim != 3) {
            throw std::invalid_argument("loading_covariances must be 3-D.");
        }
        if (
            static_cast<int>(av_buf.shape[0]) != n_features ||
            static_cast<int>(av_buf.shape[1]) != n_components ||
            static_cast<int>(av_buf.shape[2]) != n_components
        ) {
            throw std::invalid_argument("loading_covariances shape mismatch.");
        }
        av_ptr = static_cast<const double *>(av_buf.ptr);
    }

    for (int p = 0; p < n_obs; ++p) {
        const int i = ix_ptr[p];
        const int j = jx_ptr[p];
        if (i < 0 || i >= n_features || j < 0 || j >= n_samples) {
            throw std::invalid_argument("ix/jx entry out of range.");
        }
    }

    // Scores by sample, so that each latent vector is contiguous.
    const RowMatrix scores_by_sample =
        Eigen::Map<const RowMatrix>(s_ptr, n_components, n_samples).transpose();
    const Grouping ordered_by_sample{jx_ptr, ix_ptr, scores_by_sample.data(), a_ptr,
                                     sv_ptr, av_ptr, n_components};
    const Grouping ordered_by_feature{ix_ptr, jx_ptr, a_ptr, scores_by_sample.data(),
                                      av_ptr, sv_ptr, n_components};
    long long sample_runs = 0;
    long long feature_runs = 0;
    for (int p = 1; p < n_obs; ++p) {
        sample_runs += jx_ptr[p] != jx_ptr[p - 1];
        feature_runs += ix_ptr[p] != ix_ptr[p - 1];
    }
    const bool by_sample = sample_runs <= feature_runs;

    const int threads = resolve_num_threads(num_cpu, std::max(1, n_obs));
    std::vector<double> partials(static_cast<std::size_t>(threads), 0.0);

    std::exception_ptr worker_error;
    std::mutex error_mutex;

    auto worker = [&](int worker_id, int p_start, int p_end) {
        try {
            partials[static_cast<std::size_t>(worker_id)] =
                by_sample ? grouped_sum(ordered_by_sample, p_start, p_end)
                          : grouped_sum(ordered_by_feature, p_start, p_end);
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!worker_error) {
                worker_error = std::current_exception();
            }
        }
    };

    {
        py::gil_scoped_release release;

        if (threads == 1) {
            worker(0, 0, n_obs);
        } else {
            std::vector<std::thread> pool;
            vbpca_threads::ThreadJoiner joining(pool);
            pool.reserve(static_cast<std::size_t>(threads));

            const int per_thread = n_obs / threads;
            const int remainder = n_obs % threads;

            int current = 0;
            for (int t = 0; t < threads; ++t) {
                const int extra = (t < remainder) ? 1 : 0;
                const int start = current;
                const int end = start + per_thread + extra;
                current = end;
                pool.emplace_back(worker, t, start, end);
            }

            for (auto &th : pool) {
                th.join();
            }
        }
    }

    if (worker_error) {
        std::rethrow_exception(worker_error);
    }

    double total = 0.0;
    for (double part : partials) {
        total += part;
    }
    return total;
}

}  // namespace

PYBIND11_MODULE(noise_update_kernels, m) {
    m.def("effective_thread_count", [](int requested, int n_items) { return resolve_num_threads(requested, n_items); });

    m.doc() = "Noise variance accumulation kernels for VB-PCA.";

    m.def(
        "noise_sxv_sum",
        &noise_sxv_sum,
        py::arg("ix"),
        py::arg("jx"),
        py::arg("loadings"),
        py::arg("scores"),
        py::arg("sv_by_col"),
        py::arg("loading_covariances") = py::none(),
        py::arg("num_cpu") = 0
    );
}
