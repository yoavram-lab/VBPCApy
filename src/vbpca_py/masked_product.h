#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <vector>

#include "thread_workers.h"

namespace vbpca_linalg {

// Sums of symmetric k x k terms over the selected items of several outputs.
// All sums of a batch are one matrix product of the terms, packed as lower
// triangles, and a 0/1 matrix. That costs the same for every selection, but a
// matrix product is several times faster per term than adding them one by one.
// Batches and chunks of items have sizes that depend on the shape only, and the
// sums of the chunks are added in one order, so results do not depend on the
// thread count.
class MaskedProduct {
public:
    // Call ``use(product, start, first, last)`` for ranges [first, last) that cover
    // all outputs, with the sums of a batch whose first output is ``start``.
    // ``pack(item, out, scratch)`` writes a packed term, with a scratch vector of
    // length ``rank``, and ``select(item, output)`` tells whether the output
    // includes it. Threads share the batches, or the items of one batch after the
    // other if there are too few batches.
    template <typename Pack, typename Select, typename Use>
    static void for_each_batch(
        Eigen::Index rank, int n_items, int n_outputs, int threads,
        Pack pack, Select select, Use use
    ) {
        const int n_batches = (n_outputs - 1) / kOutputs + 1;
        const int across = std::min(threads, n_batches);
        const int within = std::min(threads, (n_items - 1) / chunk_size(n_items) + 1);
        const auto run = [&](int first_batch, int last_batch, int inner) {
            MaskedProduct product(rank, n_items, inner);
            for (int b = first_batch; b < last_batch; ++b) {
                const int start = b * kOutputs;
                const int count = std::min(+kOutputs, n_outputs - start);
                product.compute(count, pack, [&](int item, int output) {
                    return select(item, start + output);
                });
                vbpca_threads::parallel_ranges(
                    count, inner == 1 ? 1 : std::min(threads, count),
                    [&](int first, int last) {
                        use(&product, start, start + first, start + last);
                    });
            }
        };
        if (within > across) {
            run(0, n_batches, within);
        } else {
            vbpca_threads::parallel_ranges(
                n_batches, across, [&](int first, int last) { run(first, last, 1); });
        }
    }

    // False if a term of any item, selected or not, is not finite.
    bool finite(int output) const { return sums_.col(output).allFinite(); }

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
    // Two products for one sum need more terms, and do not pay off at low rank.
    static bool worthwhile(
        double n_selected, double n_items, double n_outputs, double rank, int products = 1
    ) {
        const bool cached = n_items * rank * rank * sizeof(double) < 16e6;
        const double fraction = (cached ? 0.3 : 0.1) * (products == 1 ? 1.0 : 1.5);
        return n_outputs >= 8 && (products == 1 || rank >= 12) &&
               n_selected > fraction * n_items * n_outputs;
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
    static constexpr int kOutputs = 64;
    static constexpr int kItems = 256;
    static constexpr int kChunks = 16;

    struct Workspace {
        Eigen::MatrixXd packed;
        Eigen::MatrixXd selected;
        Eigen::VectorXd scratch;
    };

    // At most kChunks chunks, which bounds the memory for their sums.
    static int chunk_size(int n_items) {
        const int size = (n_items - 1) / kChunks + 1;
        return size <= kItems ? std::max(size, kItems / 2)
                              : ((size - 1) / kItems + 1) * kItems;
    }

    MaskedProduct(Eigen::Index rank, int n_items, int threads)
        : rank_(rank),
          n_items_(n_items),
          chunk_(chunk_size(n_items)),
          threads_(threads),
          workspaces_(static_cast<std::size_t>(threads)),
          partials_(threads == 1 ? 1 : static_cast<std::size_t>((n_items - 1) / chunk_ + 1)) {}

    template <typename Pack, typename Select>
    void compute(int n_outputs, Pack pack, Select select) {
        const Eigen::Index size = rank_ * (rank_ + 1) / 2;
        sums_.setZero(size, n_outputs);
        std::atomic<std::size_t> next{0};
        vbpca_threads::parallel_ranges(
            (n_items_ - 1) / chunk_ + 1, threads_, [&](int first, int last) {
                Workspace &space = workspaces_[next++];
                space.packed.resize(size, std::min(n_items_, +kItems));
                space.selected.resize(space.packed.cols(), n_outputs);
                space.scratch.resize(rank_);
                for (int chunk = first; chunk < last; ++chunk) {
                    Eigen::MatrixXd &partial =
                        partials_[threads_ == 1 ? 0 : static_cast<std::size_t>(chunk)];
                    partial.setZero(size, n_outputs);
                    const int begin = chunk * chunk_;
                    const int end = begin + std::min(chunk_, n_items_ - begin);
                    for (int start = begin; start < end; start += kItems) {
                        const int count = std::min(+kItems, end - start);
                        for (int item = 0; item < count; ++item) {
                            pack(start + item, space.packed.col(item).data(), space.scratch);
                            for (int output = 0; output < n_outputs; ++output) {
                                space.selected(item, output) =
                                    select(start + item, output) ? 1.0 : 0.0;
                            }
                        }
                        partial.noalias() += space.packed.leftCols(count) *
                                             space.selected.topRows(count);
                    }
                    if (threads_ == 1) sums_ += partial;
                }
            });
        if (threads_ > 1) {
            for (const Eigen::MatrixXd &partial : partials_) sums_ += partial;
        }
    }

    Eigen::Index rank_;
    int n_items_;
    int chunk_;
    int threads_;
    std::vector<Workspace> workspaces_;
    std::vector<Eigen::MatrixXd> partials_;
    Eigen::MatrixXd sums_;
};

}  // namespace vbpca_linalg
