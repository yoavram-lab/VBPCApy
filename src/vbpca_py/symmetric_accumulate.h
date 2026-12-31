#pragma once

#include <Eigen/Dense>

#include <algorithm>

namespace vbpca_linalg {

// Accumulate symmetric k x k terms in the lower triangle only, then mirror.
// ``covariance`` must be contiguous and symmetric up to rounding: only one
// triangle is read, so row or column storage is immaterial.
inline void add_covariance(Eigen::MatrixXd &lower, const double *covariance, double sign) {
    const Eigen::Index k = lower.cols();
    for (Eigen::Index c = 0; c < k; ++c) {
        lower.col(c).tail(k - c) +=
            sign * Eigen::Map<const Eigen::VectorXd>(covariance + c * k + c, k - c);
    }
}

// Adds sign * v v' for a sequence of vectors, in blocks of at most kBlock so
// that the buffer does not grow with the data.
class OuterAccumulator {
public:
    OuterAccumulator(Eigen::Index rank, Eigen::Index max_vectors)
        : buffer_(rank, std::max<Eigen::Index>(1, std::min<Eigen::Index>(max_vectors, +kBlock))) {}

    template <typename Vector>
    void add(Eigen::MatrixXd &lower, const Vector &vector, double sign) {
        if (count_ == buffer_.cols()) flush(lower, sign);
        buffer_.col(count_) = vector;
        ++count_;
    }

    // Add the remaining vectors, then copy the lower triangle to the upper one.
    void finish(Eigen::MatrixXd &lower, double sign) {
        flush(lower, sign);
        const Eigen::Index k = lower.cols();
        for (Eigen::Index c = 1; c < k; ++c) {
            for (Eigen::Index r = 0; r < c; ++r) lower(r, c) = lower(c, r);
        }
    }

private:
    static constexpr Eigen::Index kBlock = 256;

    void flush(Eigen::MatrixXd &lower, double sign) {
        if (count_ > 0) {
            lower.selfadjointView<Eigen::Lower>().rankUpdate(buffer_.leftCols(count_), sign);
        }
        count_ = 0;
    }

    Eigen::MatrixXd buffer_;
    Eigen::Index count_ = 0;
};

}  // namespace vbpca_linalg
