#pragma once

#include <Eigen/Dense>

namespace vbpca_linalg {

// Accumulate symmetric k x k terms in the lower triangle only, then mirror.
// ``covariance`` is a contiguous symmetric matrix, so row or column storage
// is immaterial.
inline void add_covariance(Eigen::MatrixXd &lower, const double *covariance, double sign) {
    const Eigen::Index k = lower.cols();
    for (Eigen::Index c = 0; c < k; ++c) {
        lower.col(c).tail(k - c) +=
            sign * Eigen::Map<const Eigen::VectorXd>(covariance + c * k + c, k - c);
    }
}

// Add sign * vectors * vectors' (one vector per column) and fill the upper triangle.
template <typename Vectors>
inline void add_outer_and_mirror(Eigen::MatrixXd &lower, const Vectors &vectors, double sign) {
    if (vectors.cols() > 0) {
        lower.selfadjointView<Eigen::Lower>().rankUpdate(vectors, sign);
    }
    lower.triangularView<Eigen::StrictlyUpper>() = lower.transpose();
}

}  // namespace vbpca_linalg
