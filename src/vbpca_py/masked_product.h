#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "thread_workers.h"

namespace vbpca_linalg {

// Sums of symmetric k x k terms over the selected items of several outputs.
// All sums of a batch are one matrix product of the terms, packed as lower
// triangles, and a 0/1 matrix. That costs the same for every selection, but a
// matrix product is several times faster per term than adding them one by one.
// Batches of outputs and chunks of items have sizes that depend on the shape only,
// and the sums of the chunks are added in one order, so results do not depend on
// the thread count.
class MaskedProduct {
public:
    // Call ``use(product, start, first, last)`` for ranges [first, last) that cover
    // all outputs, with the sums of a batch whose first output is ``start``.
    // ``pack(item, out, scratch)`` writes a packed term, with a scratch vector of
    // length ``rank``, and ``select(item, output)`` tells whether the output
    // includes it. Threads share the batches. If there are more threads, they share
    // the chunks of all batches and then, unless ``use`` is ``cheap``, the outputs.
    template <typename Pack, typename Select, typename Use>
    static void for_each_batch(
        Eigen::Index rank, int n_items, int n_outputs, int threads,
        Pack pack, Select select, Use use, bool cheap = false
    ) {
        const int n_batches = (n_outputs - 1) / kOutputs + 1;
        const int chunk = chunk_size(n_items, n_batches);
        const int n_chunks = (n_items - 1) / chunk + 1;
        const auto outputs = [&](int b) { return std::min(+kOutputs, n_outputs - b * kOutputs); };
        const auto add_up = [&](int b, int c, Workspace &space, Eigen::MatrixXd &sums) {
            const int begin = c * chunk;
            chunk_sums(
                rank, begin, begin + std::min(chunk, n_items - begin), outputs(b), pack,
                [&](int item, int output) { return select(item, b * kOutputs + output); },
                space, sums);
        };
        if (n_batches >= threads) {
            vbpca_threads::parallel_ranges(n_batches, threads, [&](int first, int last) {
                Workspace space;
                MaskedProduct product(rank);
                Eigen::MatrixXd partial;
                for (int b = first; b < last; ++b) {
                    add_up(b, 0, space, product.sums_);
                    for (int c = 1; c < n_chunks; ++c) {
                        add_up(b, c, space, partial);
                        product.sums_ += partial;
                    }
                    const int start = b * kOutputs;
                    use(&product, start, start, start + outputs(b));
                }
            });
            return;
        }
        // Fewer batches than threads, and at most kChunks + n_batches chunks.
        std::vector<Eigen::MatrixXd> partials(static_cast<std::size_t>(n_batches * n_chunks));
        vbpca_threads::parallel_ranges(
            n_batches * n_chunks, std::min(threads, n_batches * n_chunks),
            [&](int first, int last) {
                Workspace space;
                for (int task = first; task < last; ++task) {
                    add_up(task / n_chunks, task % n_chunks, space,
                           partials[static_cast<std::size_t>(task)]);
                }
            });
        std::vector<MaskedProduct> products(
            static_cast<std::size_t>(n_batches), MaskedProduct(rank));
        for (std::size_t task = 0; task < partials.size(); ++task) {
            const std::size_t count = static_cast<std::size_t>(n_chunks);
            Eigen::MatrixXd &sums = products[task / count].sums_;
            if (task % count == 0) {
                sums.swap(partials[task]);
            } else {
                sums += partials[task];
            }
        }
        vbpca_threads::parallel_ranges(
            n_outputs, cheap ? 1 : std::min(threads, n_outputs), [&](int first, int last) {
                while (first < last) {
                    const int b = first / kOutputs;
                    const int end = std::min(last, (b + 1) * kOutputs);
                    use(&products[static_cast<std::size_t>(b)], b * kOutputs, first, end);
                    first = end;
                }
            });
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
    // for ranks 12 to 64: it is faster from about 30% on, and from about 15% if the
    // covariances do not fit into the cache, where each addition waits for memory.
    // Two products for one sum need more terms, and pay off from rank 12 and about
    // 4 MB of covariances on.
    static bool worthwhile(
        double n_selected, double n_items, double n_outputs, double rank, int products = 1
    ) {
        const double bytes = n_items * rank * rank * sizeof(double);
        const double fraction = (bytes < 16e6 ? 0.3 : 0.15) * (products == 1 ? 1.0 : 1.5);
        return n_outputs >= 8 && (products == 1 || (rank >= 12 && bytes >= 4e6)) &&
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

    // About kChunks chunks for all batches together, which bounds their memory.
    static int chunk_size(int n_items, int n_batches) {
        const int chunks = (kChunks - 1) / n_batches + 1;
        const int size = (n_items - 1) / chunks + 1;
        return size <= kItems ? std::max(size, kItems / 2)
                              : ((size - 1) / kItems + 1) * kItems;
    }

    explicit MaskedProduct(Eigen::Index rank) : rank_(rank) {}

    template <typename Pack, typename Select>
    static void chunk_sums(
        Eigen::Index rank, int begin, int end, int n_outputs, Pack &pack, Select select,
        Workspace &space, Eigen::MatrixXd &sums
    ) {
        const Eigen::Index size = rank * (rank + 1) / 2;
        const int rows = std::min(end - begin, +kItems);
        if (space.packed.cols() < rows) space.packed.resize(size, rows);
        if (space.selected.rows() < rows || space.selected.cols() != n_outputs) {
            space.selected.resize(rows, n_outputs);
        }
        space.scratch.resize(rank);
        sums.setZero(size, n_outputs);
        for (int start = begin; start < end; start += kItems) {
            const int count = std::min(+kItems, end - start);
            for (int item = 0; item < count; ++item) {
                pack(start + item, space.packed.col(item).data(), space.scratch);
                for (int output = 0; output < n_outputs; ++output) {
                    space.selected(item, output) = select(start + item, output) ? 1.0 : 0.0;
                }
            }
            sums.noalias() += space.packed.leftCols(count) * space.selected.topRows(count);
        }
    }

    Eigen::Index rank_;
    Eigen::MatrixXd sums_;
};

}  // namespace vbpca_linalg
