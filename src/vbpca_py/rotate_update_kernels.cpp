#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>


#include "thread_limits.h"
#include "thread_workers.h"
namespace py = pybind11;

namespace {

// Starting a thread costs about as much as this many multiplications.
constexpr double WORK_PER_THREAD = 1e6;

int transform_threads(int requested, int n_items, int k) {
    if (requested == 1) {
        return 1;
    }
    const double work = 2.0 * n_items * static_cast<double>(k) * k * k;
    const int useful = static_cast<int>(
        std::min(static_cast<double>(n_items), work / WORK_PER_THREAD));
    if (useful <= 1) {
        return 1;
    }
    return std::min(vbpca_threads::resolve_thread_count(requested, n_items), useful);
}

// Give the array that a list of covariances was split from. The list qualifies if
// item i is a view of row i of one C-ordered double array, for every row.
py::object shared_stack(const py::list &covariances) {
    const std::size_t count = covariances.size();
    if (count == 0 || !py::isinstance<py::array>(covariances[0])) {
        return py::none();
    }
    const py::object owner = py::reinterpret_borrow<py::array>(covariances[0]).base();
    if (!owner || !py::isinstance<py::array_t<double, py::array::c_style>>(owner)) {
        return py::none();
    }
    const auto stack = py::reinterpret_borrow<py::array>(owner);
    if (stack.ndim() != 3 || stack.shape(0) != static_cast<py::ssize_t>(count)) {
        return py::none();
    }
    const auto *start = static_cast<const char *>(stack.data());
    for (std::size_t i = 0; i < count; ++i) {
        const py::handle entry = covariances[i];
        if (!py::isinstance<py::array_t<double>>(entry)) {
            return py::none();
        }
        const auto item = py::reinterpret_borrow<py::array>(entry);
        if (!item.base().is(owner) || item.ndim() != 2
            || item.shape(0) != stack.shape(1) || item.shape(1) != stack.shape(2)
            || item.strides(0) != stack.strides(1) || item.strides(1) != stack.strides(2)
            || static_cast<const char *>(item.data())
                != start + static_cast<py::ssize_t>(i) * stack.strides(0)) {
            return py::none();
        }
    }
    return owner;
}

py::array_t<double> congruence_transform_stack(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &cov_stack,
    const Eigen::MatrixXd &left,
    const Eigen::MatrixXd &right,
    int num_cpu
) {
    const auto cov_buf = cov_stack.request();
    if (cov_buf.ndim != 3) {
        throw std::invalid_argument("cov_stack must be a 3-D array with shape (n_items, k, k).");
    }

    const int n_items = static_cast<int>(cov_buf.shape[0]);
    const int k = static_cast<int>(cov_buf.shape[1]);
    const int k2 = static_cast<int>(cov_buf.shape[2]);
    if (k != k2) {
        throw std::invalid_argument("cov_stack trailing dimensions must be square (k, k).");
    }
    if (n_items < 0 || k < 0) {
        throw std::invalid_argument("cov_stack dimensions must be non-negative.");
    }

    if (left.rows() != k || left.cols() != k) {
        throw std::invalid_argument("left must have shape (k, k) matching cov_stack.");
    }
    if (right.rows() != k || right.cols() != k) {
        throw std::invalid_argument("right must have shape (k, k) matching cov_stack.");
    }

    py::array_t<double> out({n_items, k, k});

    if (n_items == 0 || k == 0) {
        return out;
    }

    const auto *in_ptr = static_cast<const double *>(cov_buf.ptr);
    auto *out_ptr = out.mutable_data();

    const std::size_t mat_elems = static_cast<std::size_t>(k) * static_cast<std::size_t>(k);
    // Respect the incoming numpy strides so we handle both C- and F-contiguous
    // cov_stack inputs without copying or misinterpreting memory layout.
    const std::size_t stride_item = static_cast<std::size_t>(cov_buf.strides[0]) / sizeof(double);
    const std::ptrdiff_t stride_row = cov_buf.strides[1] / static_cast<std::ptrdiff_t>(sizeof(double));
    const std::ptrdiff_t stride_col = cov_buf.strides[2] / static_cast<std::ptrdiff_t>(sizeof(double));
    const Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic> eigen_stride(stride_row, stride_col);

    // Each covariance is transformed alone, so the number of threads cannot change
    // the result.
    const int threads = transform_threads(num_cpu, n_items, k);
    const auto transform = [&](int begin, int end) {
        Eigen::MatrixXd transformed(k, k);
        for (int i = begin; i < end; ++i) {
            const auto *cov_base = in_ptr + static_cast<std::size_t>(i) * stride_item;
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>> cov_i(
                cov_base, k, k, eigen_stride);

            transformed.noalias() = left * cov_i * right;

            const std::size_t base_out = static_cast<std::size_t>(i) * mat_elems;
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> out_i(
                out_ptr + base_out, k, k);
            out_i = transformed;
        }
    };
    {
        py::gil_scoped_release release;
        vbpca_threads::parallel_ranges(n_items, threads, transform);
    }

    return out;
}

py::dict weighted_cov_eigh_psd(
    const Eigen::MatrixXd &base,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &cov_stack,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &weights,
    double normalizer
) {
    const int k = static_cast<int>(base.rows());
    if (base.cols() != k) {
        throw std::invalid_argument("base must be square with shape (k, k).");
    }
    if (!(normalizer > 0.0)) {
        throw std::invalid_argument("normalizer must be positive.");
    }

    const auto cov_buf = cov_stack.request();
    const auto w_buf = weights.request();

    if (cov_buf.ndim != 3) {
        throw std::invalid_argument("cov_stack must be 3-D with shape (n, k, k).");
    }
    if (w_buf.ndim != 1) {
        throw std::invalid_argument("weights must be 1-D with shape (n,).");
    }

    const int n_items = static_cast<int>(cov_buf.shape[0]);
    const int cov_k1 = static_cast<int>(cov_buf.shape[1]);
    const int cov_k2 = static_cast<int>(cov_buf.shape[2]);
    if (cov_k1 != k || cov_k2 != k) {
        throw std::invalid_argument("cov_stack trailing dimensions must match base shape.");
    }
    if (static_cast<int>(w_buf.shape[0]) != n_items) {
        throw std::invalid_argument("weights length must match cov_stack size.");
    }

    // Rank zero has a valid empty eigensystem. Eigen's dynamic-size solver
    // does not support this case; keep it out of the native decomposition.
    // Validate all input shapes and the normalizer before returning.
    if (k == 0) {
        py::dict out;
        out["cov"] = Eigen::MatrixXd(0, 0);
        out["eigvals"] = Eigen::VectorXd(0);
        out["eigvecs"] = Eigen::MatrixXd(0, 0);
        return out;
    }

    Eigen::MatrixXd cov = base;
    if (n_items > 0) {
        const auto *stack_ptr = static_cast<const double *>(cov_buf.ptr);
        const auto *weights_ptr = static_cast<const double *>(w_buf.ptr);
        const std::size_t mat_elems =
            static_cast<std::size_t>(k) * static_cast<std::size_t>(k);
        for (int i = 0; i < n_items; ++i) {
            const double w = weights_ptr[i];
            if (w == 0.0) {
                continue;
            }
            const std::size_t base_idx = static_cast<std::size_t>(i) * mat_elems;
            Eigen::Map<
                const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            > cov_i(stack_ptr + base_idx, k, k);
            cov.noalias() += w * cov_i;
        }
    }

    cov /= normalizer;
    cov = 0.5 * (cov + cov.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(cov);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen decomposition failed in rotate_update_kernels.");
    }

    Eigen::VectorXd eigvals = solver.eigenvalues();
    eigvals = eigvals.cwiseMax(0.0);

    py::dict out;
    out["cov"] = cov;
    out["eigvals"] = eigvals;
    out["eigvecs"] = solver.eigenvectors();
    return out;
}

}  // namespace

PYBIND11_MODULE(rotate_update_kernels, m) {
    m.doc() = "C++ kernels for rotate_to_pca covariance transforms.";

    m.def(
        "congruence_transform_stack",
        &congruence_transform_stack,
        py::arg("cov_stack"),
        py::arg("left"),
        py::arg("right"),
        py::arg("num_cpu") = 0,
        "Apply batched congruence-like transforms to covariance stack.\n\n"
        "For each item i, computes: out[i] = left @ cov_stack[i] @ right.\n"
        "num_cpu=0 uses the allowed CPUs for large stacks. The result does not\n"
        "depend on the number of threads."
    );

    m.def(
        "shared_stack",
        &shared_stack,
        py::arg("covariances"),
        "Return the 3-D array whose rows are the given views, in order, or None."
    );

    m.def(
        "weighted_cov_eigh_psd",
        &weighted_cov_eigh_psd,
        py::arg("base"),
        py::arg("cov_stack"),
        py::arg("weights"),
        py::arg("normalizer"),
        "Build weighted covariance matrix and run symmetric PSD eigendecomposition.\n\n"
        "Computes: cov = (base + sum_i weights[i] * cov_stack[i]) / normalizer,\n"
        "then symmetrizes and returns (cov, eigvals, eigvecs)."
    );
}
