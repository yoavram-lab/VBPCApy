#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "masked_product.h"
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
    Eigen::Index longest_run;
};

using ConstVector = Eigen::Map<const Eigen::VectorXd>;
using ConstMatrix = Eigen::Map<const Eigen::MatrixXd>;

// v' C v, multiplied out term by term so that a huge v and a tiny C do not
// overflow on the way.
double quadratic_form(const double *vector, const double *covariance, Eigen::Index rank) {
    double total = 0.0;
    for (Eigen::Index r = 0; r < rank; ++r) {
        if (vector[r] == 0.0) continue;
        for (Eigen::Index c = 0; c < rank; ++c) {
            total += vector[r] * covariance[r * rank + c] * vector[c];
        }
    }
    return total;
}

// Sum over observations of
//   w' C_x w + x' C_w x + trace(C_x C_w),
// one observed cell at a time.
double cellwise_sum(const Grouping &g, int start, int end) {
    const Eigen::Index rank = g.rank;
    const Eigen::Index size = rank * rank;
    double total = 0.0;
    for (int p = start; p < end; ++p) {
        const Eigen::Index own = g.own_index[p];
        const Eigen::Index other = g.other_index[p];
        if (g.other_cov != nullptr) {
            total += quadratic_form(
                g.own_mean + own * rank, g.other_cov + other * size, rank);
        }
        if (g.own_cov != nullptr) {
            const double *covariance = g.own_cov + own * size;
            total += quadratic_form(g.other_mean + other * rank, covariance, rank);
            if (g.other_cov != nullptr) {
                const double *other_covariance = g.other_cov + other * size;
                double trace = 0.0;
                for (Eigen::Index e = 0; e < size; ++e) {
                    trace += covariance[e] * other_covariance[e];
                }
                total += trace;
            }
        }
    }
    return total;
}

// Runs with fewer than this many vector elements are cheaper cell by cell.
constexpr Eigen::Index kMinGroupedElements = 32;

// The same sum. Within a run the own covariance C and vector m are constant, so
// the sum over the run is
//   <C, sum(o o') + sum(O)> + m' sum(O) m
// for the other vectors o and covariances O. Accumulating the two inner sums
// first leaves one vectorizable pass over each other covariance. The inner sums
// can overflow although every cell is finite; such runs are summed by cell.
double grouped_sum(const Grouping &g, int start, int end) {
    const Eigen::Index rank = g.rank;
    const Eigen::Index size = rank * rank;
    Eigen::MatrixXd outer(rank, rank);
    Eigen::MatrixXd covariance(rank, rank);
    vbpca_linalg::OuterAccumulator accumulator(rank, g.longest_run);
    double total = 0.0;
    int p = start;
    while (p < end) {
        const Eigen::Index own = g.own_index[p];
        int stop = p + 1;
        while (stop < end && g.own_index[stop] == own) ++stop;
        if ((stop - p) * rank < kMinGroupedElements) {
            total += cellwise_sum(g, p, stop);
            p = stop;
            continue;
        }

        double run = 0.0;
        if (g.other_cov != nullptr) {
            covariance.setZero();
            for (int q = p; q < stop; ++q) {
                vbpca_linalg::add_covariance(
                    covariance, g.other_cov + g.other_index[q] * size, 1.0);
            }
            covariance.triangularView<Eigen::StrictlyUpper>() = covariance.transpose();
            const ConstVector mean(g.own_mean + own * rank, rank);
            run += mean.dot(covariance * mean);
        }
        if (g.own_cov != nullptr) {
            const ConstMatrix cov(g.own_cov + own * size, rank, rank);
            outer.setZero();
            for (int q = p; q < stop; ++q) {
                accumulator.add(
                    outer, ConstVector(g.other_mean + g.other_index[q] * rank, rank), 1.0);
            }
            accumulator.finish(outer, 1.0);
            run += cov.cwiseProduct(outer).sum();
            if (g.other_cov != nullptr) run += cov.cwiseProduct(covariance).sum();
        }
        total += std::isfinite(run) ? run : cellwise_sum(g, p, stop);
        p = stop;
    }
    return total;
}

// One run of observations that share the own index.
struct Run {
    int begin;
    int end;
};

// Whether no run contains one cell twice, which a 0/1 matrix cannot express.
bool distinct_cells(const Grouping &g, const std::vector<Run> &runs, int n_other) {
    std::vector<int> last(static_cast<std::size_t>(n_other), -1);
    for (std::size_t r = 0; r < runs.size(); ++r) {
        for (int p = runs[r].begin; p < runs[r].end; ++p) {
            int &seen = last[static_cast<std::size_t>(g.other_index[p])];
            if (seen == static_cast<int>(r)) return false;
            seen = static_cast<int>(r);
        }
    }
    return true;
}

// The same sums for batches of runs, each batch with two matrix products. Writes
// the total of each run, so that the caller adds them in one order.
void product_sums(
    const Grouping &g, const std::vector<Run> &runs, Eigen::Index n_other,
    int first_run, int last_run, double *totals
) {
    const Eigen::Index rank = g.rank;
    const Eigen::Index size = rank * rank;
    constexpr int batch = vbpca_linalg::MaskedProduct::kOutputs;
    vbpca_linalg::MaskedProduct covariances(rank, n_other);
    vbpca_linalg::MaskedProduct outers(g.own_cov == nullptr ? 0 : rank, n_other);
    Eigen::Matrix<unsigned char, Eigen::Dynamic, Eigen::Dynamic> observed(n_other, batch);
    Eigen::MatrixXd sum(rank, rank);
    for (int start = first_run; start < last_run; start += batch) {
        const int count = std::min(batch, last_run - start);
        observed.setZero();
        for (int r = 0; r < count; ++r) {
            const Run &run = runs[static_cast<std::size_t>(start + r)];
            for (int p = run.begin; p < run.end; ++p) observed(g.other_index[p], r) = 1;
        }
        const auto select = [&](Eigen::Index item, int r) { return observed(item, r) != 0; };
        covariances.compute(
            n_other, count,
            [&](Eigen::Index item, double *out) {
                covariances.pack_covariance(out, g.other_cov + item * size, rank);
            },
            select);
        if (g.own_cov != nullptr) {
            outers.compute(
                n_other, count,
                [&](Eigen::Index item, double *out) {
                    std::fill(out, out + rank * (rank + 1) / 2, 0.0);
                    outers.add_outer(out, ConstVector(g.other_mean + item * rank, rank), rank);
                },
                select);
        }
        for (int r = 0; r < count; ++r) {
            const Run &run = runs[static_cast<std::size_t>(start + r)];
            const Eigen::Index own = g.own_index[run.begin];
            const ConstVector mean(g.own_mean + own * rank, rank);
            sum.setZero();
            covariances.add_to(sum, r);
            double total = mean.dot(sum * mean);
            if (g.own_cov != nullptr) {
                outers.add_to(sum, r);
                total += ConstMatrix(g.own_cov + own * size, rank, rank).cwiseProduct(sum).sum();
            }
            totals[start + r] =
                std::isfinite(total) ? total : cellwise_sum(g, run.begin, run.end);
        }
    }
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
    const auto longest_run = [n_obs](const int *index, long long &runs) {
        Eigen::Index longest = 1;
        Eigen::Index length = 1;
        for (int p = 1; p < n_obs; ++p) {
            if (index[p] == index[p - 1]) {
                longest = std::max(longest, ++length);
            } else {
                length = 1;
                ++runs;
            }
        }
        return longest;
    };
    long long sample_runs = 0;
    long long feature_runs = 0;
    const Eigen::Index longest_sample = longest_run(jx_ptr, sample_runs);
    const Eigen::Index longest_feature = longest_run(ix_ptr, feature_runs);
    const Grouping grouping =
        sample_runs <= feature_runs
            ? Grouping{jx_ptr, ix_ptr, scores_by_sample.data(), a_ptr,
                       sv_ptr, av_ptr, n_components, longest_sample}
            : Grouping{ix_ptr, jx_ptr, a_ptr, scores_by_sample.data(),
                       av_ptr, sv_ptr, n_components, longest_feature};

    const int n_own = sample_runs <= feature_runs ? n_samples : n_features;
    const int n_other = sample_runs <= feature_runs ? n_features : n_samples;
    const long long n_runs = std::min(sample_runs, feature_runs) + 1;
    if (n_obs > 0 && n_components > 0 && grouping.other_cov != nullptr && n_runs <= n_own &&
        vbpca_linalg::MaskedProduct::worthwhile(
            n_obs, n_other, static_cast<double>(n_runs), n_components,
            grouping.own_cov == nullptr ? 1 : 2)) {
        py::gil_scoped_release release;
        std::vector<Run> runs;
        runs.reserve(static_cast<std::size_t>(n_runs));
        for (int p = 0; p < n_obs; ++p) {
            if (p > 0 && grouping.own_index[p] == grouping.own_index[p - 1]) {
                runs.back().end = p + 1;
            } else {
                runs.push_back({p, p + 1});
            }
        }
        if (distinct_cells(grouping, runs, n_other)) {
            constexpr int batch = vbpca_linalg::MaskedProduct::kOutputs;
            const int count = static_cast<int>(runs.size());
            const int n_batches = (count - 1) / batch + 1;
            std::vector<double> totals(runs.size());
            vbpca_threads::parallel_ranges(
                n_batches, resolve_num_threads(num_cpu, n_batches),
                [&](int first, int last) {
                    product_sums(grouping, runs, n_other, first * batch,
                                 std::min(count, last * batch), totals.data());
                });
            double total = 0.0;
            for (const double value : totals) total += value;
            return total;
        }
    }

    const int threads = resolve_num_threads(num_cpu, std::max(1, n_obs));
    std::vector<double> partials(static_cast<std::size_t>(threads), 0.0);

    std::exception_ptr worker_error;
    std::mutex error_mutex;

    auto worker = [&](int worker_id, int p_start, int p_end) {
        try {
            partials[static_cast<std::size_t>(worker_id)] =
                grouped_sum(grouping, p_start, p_end);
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
