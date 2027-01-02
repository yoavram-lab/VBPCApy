#pragma once

#include <Eigen/Dense>

#include <algorithm>

namespace vbpca_linalg {

// Sums of symmetric k x k terms over the selected items of several outputs.
// All sums of a batch are one matrix product of the terms, packed as lower
// triangles, and a 0/1 matrix. That costs the same for every selection, but a
// matrix product is several times faster per term than adding them one by one.
// Batches have a fixed size, so results do not depend on the thread count.
class MaskedProduct {
public:
    static constexpr int kOutputs = 64;

    // One term for each item: covariance and, with a mean, its outer product.
    MaskedProduct(Eigen::Index rank, Eigen::Index n_items)
        : rank_(rank),
          packed_(rank * (rank + 1) / 2, std::min<Eigen::Index>(n_items, +kItems)),
          selected_(packed_.cols(), +kOutputs),
          sums_(packed_.rows(), +kOutputs) {}

    // ``pack(item, column)`` writes a packed term and ``select(item, output)``
    // tells whether the output includes it.
    template <typename Pack, typename Select>
    void compute(Eigen::Index n_items, int n_outputs, Pack pack, Select select) {
        auto sums = sums_.leftCols(n_outputs);
        sums.setZero();
        for (Eigen::Index start = 0; start < n_items; start += kItems) {
            const Eigen::Index count = std::min<Eigen::Index>(kItems, n_items - start);
            for (Eigen::Index item = 0; item < count; ++item) {
                pack(start + item, packed_.col(item).data());
                for (int output = 0; output < n_outputs; ++output) {
                    selected_(item, output) = select(start + item, output) ? 1.0 : 0.0;
                }
            }
            sums.noalias() += packed_.leftCols(count) *
                              selected_.topLeftCorner(count, n_outputs);
        }
    }

    // Add one sum to both triangles of a symmetric matrix.
    void add_to(Eigen::MatrixXd &matrix, int output) const {
        const double *value = sums_.col(output).data();
        for (Eigen::Index c = 0; c < rank_; ++c) {
            matrix(c, c) += *value++;
            for (Eigen::Index r = c + 1; r < rank_; ++r, ++value) {
                matrix(r, c) += *value;
                matrix(c, r) += *value;
            }
        }
    }

    // The product pays off unless few terms are selected. Measured with one thread
    // for ranks 12 to 64: it is faster from about 30% on, and from about 10% if the
    // covariances do not fit into the cache, where each addition waits for memory.
    static bool worthwhile(
        double n_selected, double n_items, double n_outputs, double rank, int products = 1
    ) {
        const bool cached = n_items * rank * rank * sizeof(double) < 16e6;
        const double fraction = (cached ? 0.3 : 0.1) * (products == 1 ? 1.0 : 1.5);
        return n_outputs >= 8 && n_selected > fraction * n_items * n_outputs;
    }

    static void pack_covariance(double *out, const double *covariance, Eigen::Index k) {
        for (Eigen::Index c = 0; c < k; ++c) {
            out = std::copy(covariance + c * k + c, covariance + (c + 1) * k, out);
        }
    }

    template <typename Vector>
    static void add_outer(double *out, const Vector &v, Eigen::Index k) {
        for (Eigen::Index c = 0; c < k; ++c) {
            Eigen::Map<Eigen::VectorXd>(out, k - c) += v(c) * v.tail(k - c);
            out += k - c;
        }
    }

private:
    static constexpr Eigen::Index kItems = 256;

    Eigen::Index rank_;
    Eigen::MatrixXd packed_;
    Eigen::MatrixXd selected_;
    Eigen::MatrixXd sums_;
};

}  // namespace vbpca_linalg
