#include "search.hpp"

#include <algorithm>
#include <tuple>

namespace cvrp {
namespace {

Node prev_node(const Route& route, Node pos) {
    return pos > 0 ? route[pos - 1] : Node{0};
}

Node next_node(const Route& route, Node pos) {
    return pos + 1 < route.size() ? route[pos + 1] : Node{0};
}

} // namespace

// For each customer i, keep up to k nearest customers ordered by (distance, customer index).
Neighbors nearest(const Instance& inst, std::size_t k) {
    const Node n = inst.nodes.size();
    Neighbors list(n);
    for (Node i = 1; i < n; ++i) {
        auto& row = list[i];
        row.reserve(n - 2);
        for (Node j = 1; j < n; ++j) {
            if (j != i) {
                row.push_back(j);
            }
        }
        const auto by_dist = [&](Node a, Node b) {
            return std::make_tuple(inst.dist(i, a), a) < std::make_tuple(inst.dist(i, b), b);
        };
        const std::size_t limit = std::min(k, row.size());
        std::partial_sort(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(limit),
                          row.end(), by_dist);
        row.resize(limit);
    }
    return list;
}

LocalSearch::LocalSearch(const Instance& inst, const Neighbors& neighbors, Solution initial)
    : inst_(inst), neighbors_(neighbors), sol_(std::move(initial)), location_(inst.nodes.size()) {
    refresh();
    seek();
}

void LocalSearch::refresh() {
    loads_.assign(sol_.routes.size(), 0);
    for (Node r = 0; r < sol_.routes.size(); ++r) {
        for (Node p = 0; p < sol_.routes[r].size(); ++p) {
            const Node customer = sol_.routes[r][p];
            location_[customer] = {r, p};
            loads_[r] += inst_.nodes[customer].demand;
        }
    }
    customer_ = 1;
    neighbor_idx_ = 0;
    phase_ = Phase::Relocate;
    insert_after_ = false;
}

void LocalSearch::seek() {
    while (phase_ != Phase::Done) {
        if (customer_ >= inst_.nodes.size()) {
            phase_ = static_cast<Phase>(static_cast<int>(phase_) + 1);
            customer_ = 1;
            neighbor_idx_ = 0;
            insert_after_ = false;
            continue;
        }
        if (neighbor_idx_ >= neighbors_[customer_].size()) {
            ++customer_;
            neighbor_idx_ = 0;
            insert_after_ = false;
            continue;
        }
        const Node candidate = neighbors_[customer_][neighbor_idx_];
        const bool same_route = location_[customer_].route == location_[candidate].route;
        const bool want_same_route = (phase_ == Phase::TwoOpt);
        if (same_route == want_same_route) {
            return;
        }
        ++neighbor_idx_;
        insert_after_ = false;
    }
    done_ = true;
}

Cost LocalSearch::try_relocate(Node a, Node b) {
    const auto [src_idx, pos_a] = location_[a];
    const auto [dst_idx, pos_b] = location_[b];
    const Cost demand_a = inst_.nodes[a].demand;
    if (demand_a > inst_.capacity - loads_[dst_idx]) {
        return 0;
    }

    auto& src = sol_.routes[src_idx];
    auto& dst = sol_.routes[dst_idx];
    const Node prev_a = prev_node(src, pos_a);
    const Node next_a = next_node(src, pos_a);

    const Node insert_pos = pos_b + (insert_after_ ? 1 : 0);
    const Node left_b = prev_node(dst, insert_pos);
    const Node right_b = insert_pos < dst.size() ? dst[insert_pos] : Node{0};

    const Cost removed = inst_.dist(prev_a, a) + inst_.dist(a, next_a) + inst_.dist(left_b, right_b);
    const Cost added = inst_.dist(prev_a, next_a) + inst_.dist(left_b, a) + inst_.dist(a, right_b);
    const Cost delta = added - removed;

    if (delta < 0) {
        dst.insert(dst.begin() + static_cast<std::ptrdiff_t>(insert_pos), a);
        src.erase(src.begin() + static_cast<std::ptrdiff_t>(pos_a));
        if (src.empty()) {
            sol_.routes.erase(sol_.routes.begin() + static_cast<std::ptrdiff_t>(src_idx));
        }
    }
    return delta;
}

Cost LocalSearch::try_swap(Node a, Node b) {
    const auto [idx_a, pos_a] = location_[a];
    const auto [idx_b, pos_b] = location_[b];
    const Cost demand_a = inst_.nodes[a].demand;
    const Cost demand_b = inst_.nodes[b].demand;
    if (demand_b > inst_.capacity - (loads_[idx_a] - demand_a) ||
        demand_a > inst_.capacity - (loads_[idx_b] - demand_b)) {
        return 0;
    }

    auto& route_a = sol_.routes[idx_a];
    auto& route_b = sol_.routes[idx_b];
    const Node prev_a = prev_node(route_a, pos_a);
    const Node next_a = next_node(route_a, pos_a);
    const Node prev_b = prev_node(route_b, pos_b);
    const Node next_b = next_node(route_b, pos_b);

    const Cost removed = inst_.dist(prev_a, a) + inst_.dist(a, next_a) +
                         inst_.dist(prev_b, b) + inst_.dist(b, next_b);
    const Cost added = inst_.dist(prev_a, b) + inst_.dist(b, next_a) +
                       inst_.dist(prev_b, a) + inst_.dist(a, next_b);
    const Cost delta = added - removed;

    if (delta < 0) {
        std::swap(route_a[pos_a], route_b[pos_b]);
    }
    return delta;
}

Cost LocalSearch::try_two_opt(Node a, Node b) {
    const auto [route_idx, pos_a] = location_[a];
    const Node pos_b = location_[b].pos;
    auto& route = sol_.routes[route_idx];

    const Node lo = std::min(pos_a, pos_b);
    const Node hi = std::max(pos_a, pos_b);
    const Node prev_lo = prev_node(route, lo);
    const Node next_hi = next_node(route, hi);

    // Symmetric distances: reversing [lo..hi] only changes the two boundary edges.
    const Cost removed = inst_.dist(prev_lo, route[lo]) + inst_.dist(route[hi], next_hi);
    const Cost added = inst_.dist(prev_lo, route[hi]) + inst_.dist(route[lo], next_hi);
    const Cost delta = added - removed;

    if (delta < 0) {
        std::reverse(route.begin() + static_cast<std::ptrdiff_t>(lo),
                     route.begin() + static_cast<std::ptrdiff_t>(hi + 1));
    }
    return delta;
}

bool LocalSearch::advance() {
    if (done_) {
        return false;
    }

    const Node a = customer_;
    const Node b = neighbors_[customer_][neighbor_idx_];
    ++evaluated_;

    Cost delta = 0;
    if (phase_ == Phase::Relocate) {
        delta = try_relocate(a, b);
    } else if (phase_ == Phase::Swap) {
        delta = try_swap(a, b);
    } else {
        delta = try_two_opt(a, b);
    }

    if (delta < 0) {
        sol_.cost += delta;
        refresh();
    } else if (phase_ == Phase::Relocate && !insert_after_) {
        insert_after_ = true;
    } else {
        ++neighbor_idx_;
        insert_after_ = false;
    }

    seek();
    return true;
}

} // namespace cvrp
