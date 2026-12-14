/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 * OBFD core from Rubin-Wei/Megatron-LM-muon-nvidia (see upstream.json).
 * Redistribution terms are in the adjacent LICENSE file.
 */
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
namespace py = pybind11;

struct SegmentTree {
    int n; // number of leaves (L)
    int size; // power-of-two size
    std::vector<int> tree; // max values

    SegmentTree(int L=0) { build(L); }

    void build(int L) {
        n = L;
        size = 1;
        while (size < n+1) size <<= 1;
        tree.assign(2*size, 0);
    }

    void set_leaf(int pos, int val) {
        if (pos < 1 || pos > n) return;
        int idx = size + pos;
        tree[idx] = val;
        idx >>= 1;
        while (idx) {
            tree[idx] = std::max(tree[idx<<1], tree[(idx<<1)|1]);
            idx >>= 1;
        }
    }

    int find_best_fit(int need) const {
        if (need <= 0) return 0;
        if (tree[1] < need) return 0;
        int idx = 1;
        while (idx < size) {
            int left = idx<<1;
            if (tree[left] >= need) idx = left;
            else idx = left|1;
        }
        int leaf_pos = idx - size;
        if (leaf_pos >= 1 && leaf_pos <= n) return leaf_pos;
        return 0;
    }
};
std::vector<std::vector<int>> obfd_core(const std::vector<int> &lengths, int L) {
    if (lengths.empty() || L <= 0) return {};

    int max_len = 0;
    for (int l : lengths) max_len = std::max(max_len, l);

    // Counting sort: bucket items by length
    std::vector<std::vector<int>> count(max_len + 1);
    for (size_t i = 0; i < lengths.size(); ++i) {
        if (lengths[i] <= 0) continue;
        if (lengths[i] > L) continue; // oversized handled separately
        count[lengths[i]].push_back((int)i);
    }

    SegmentTree seg(L);
    std::vector<std::vector<int>> capacity_to_bins(L + 1);
    std::vector<int> bins_remaining;
    std::vector<std::vector<int>> bins_items;

    for (int size = max_len; size >= 1; --size) {
        for (int orig_idx : count[size]) {
            int cap = seg.find_best_fit(size);
            if (cap == 0) {
                int new_bin = (int)bins_remaining.size();
                bins_remaining.push_back(L - size);
                bins_items.emplace_back();
                bins_items.back().push_back(orig_idx);
                int new_r = L - size;
                if (new_r > 0) {
                    capacity_to_bins[new_r].push_back(new_bin);
                    seg.set_leaf(new_r, new_r);
                }
            } else {
                int bin_idx = capacity_to_bins[cap].back();
                capacity_to_bins[cap].pop_back();
                if (capacity_to_bins[cap].empty()) seg.set_leaf(cap, 0);
                bins_remaining[bin_idx] -= size;
                bins_items[bin_idx].push_back(orig_idx);
                int new_r = bins_remaining[bin_idx];
                if (new_r > 0) {
                    capacity_to_bins[new_r].push_back(bin_idx);
                    seg.set_leaf(new_r, new_r);
                }
            }
        }
    }
    return bins_items;
}


// XTuner adapter: compact CSR instead of repeating one pad marker per token.
py::tuple pack_obfd(py::array_t<int64_t, py::array::c_style> input, int capacity) {
    if (capacity <= 0 || capacity > std::numeric_limits<int>::max() / 4 || input.ndim() != 1)
        throw std::invalid_argument("OBFD requires positive capacity and 1D lengths");
    if (input.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("OBFD shard exceeds int32 document count");
    auto data = input.unchecked<1>();
    std::vector<int> lengths(input.size());
    for (ssize_t i = 0; i < input.size(); ++i) {
        if (data(i) < 0 || data(i) > capacity)
            throw std::invalid_argument("OBFD lengths must be in [0, capacity]");
        lengths[i] = static_cast<int>(data(i));
    }
    std::vector<std::vector<int>> bins;
    {
        py::gil_scoped_release release;
        bins = obfd_core(lengths, capacity);
    }
    size_t count = 0;
    for (const auto &bin : bins) count += bin.size();
    py::array_t<int64_t> boundaries(bins.size() + 1), indices(count), remaining(bins.size());
    auto b = boundaries.mutable_unchecked<1>();
    auto ids = indices.mutable_unchecked<1>();
    auto rem = remaining.mutable_unchecked<1>();
    size_t offset = 0;
    b(0) = 0;
    for (size_t i = 0; i < bins.size(); ++i) {
        int64_t used = 0;
        for (int index : bins[i]) { ids(offset++) = index; used += lengths[index]; }
        b(i + 1) = offset;
        rem(i) = capacity - used;
    }
    return py::make_tuple(boundaries, indices, remaining);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("pack", &pack_obfd);
}
