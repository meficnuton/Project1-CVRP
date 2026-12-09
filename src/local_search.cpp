#include "search.hpp"

#include <algorithm>
#include <tuple>
#include <utility>

namespace cvrp {
namespace {

Node prev_node(const Route& route, Node pos) {
    return pos > 0 ? route[pos - 1] : Node{0};
}

Node next_node(const Route& route, Node pos) {
    return pos + 1 < route.size() ? route[pos + 1] : Node{0};
}

int max_substeps(bool same_route, LSMode mode) {
    if (same_route) {
        return mode == LSMode::Basic ? 1 : 8;
    }
    return mode == LSMode::Basic ? 3 : 16;
}

} // namespace

// For each customer i, keep up to k nearest customers ordered by (distance, customer index).
Neighbors nearest(const Instance& inst, std::size_t k) {
    const Node n = inst.nodes.size();
    Neighbors list(n);
    for (Node i = 1; i < n; ++i) {
        auto& row = list[i];
        row.reserve(n > 2 ? n - 2 : 0);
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

LocalSearch::LocalSearch(const Instance& inst, const Neighbors& neighbors, Solution initial,
                         LSMode mode)
    : inst_(inst),
      neighbors_(neighbors),
      sol_(std::move(initial)),
      mode_(mode),
      location_(inst.nodes.size()) {
    init_state();
    seek();
}

void LocalSearch::init_state() {
    const Node num_routes = sol_.routes.size();
    loads_.assign(num_routes, 0);
    prefix_loads_.resize(num_routes);
    route_mod_.assign(num_routes, 1);
    cust_tested_.assign(inst_.nodes.size(), 0);

    move_clock_ = 1;
    customer_scan_start_ = 1;
    stale_customers_ = 0;
    customer_ = 1;
    neighbor_idx_ = 0;
    sub_step_ = 0;
    done_ = (inst_.nodes.size() <= 2);

    for (Node r = 0; r < num_routes; ++r) {
        rebuild_route(r);
    }
}

void LocalSearch::rebuild_route(Node r) {
    const auto& route = sol_.routes[r];
    auto& pref = prefix_loads_[r];
    pref.resize(route.size());
    Cost acc = 0;
    for (Node p = 0; p < route.size(); ++p) {
        const Node customer = route[p];
        location_[customer] = {r, p};
        acc += inst_.nodes[customer].demand;
        pref[p] = acc;
    }
    loads_[r] = acc;
    route_mod_[r] = move_clock_;
}

void LocalSearch::remove_empty_route(Node r) {
    const Node last = sol_.routes.size() - 1;
    if (r != last) {
        sol_.routes[r] = std::move(sol_.routes[last]);
        loads_[r] = loads_[last];
        prefix_loads_[r] = std::move(prefix_loads_[last]);
        route_mod_[r] = route_mod_[last];
        for (Node p = 0; p < sol_.routes[r].size(); ++p) {
            location_[sol_.routes[r][p]].route = r;
        }
    }
    sol_.routes.pop_back();
    loads_.pop_back();
    prefix_loads_.pop_back();
    route_mod_.pop_back();
}

bool LocalSearch::is_substep_applicable(Node a, Node b, int sub_step) const {
    const auto [r_a, pos_a] = location_[a];
    const auto [r_b, pos_b] = location_[b];
    const auto& route_a = sol_.routes[r_a];
    const auto& route_b = sol_.routes[r_b];

    if (r_a != r_b) {
        switch (sub_step) {
        case 0:
        case 1:
        case 2:
        case 4:
            return true;
        case 3:
            return pos_a + 1 < route_a.size() || pos_b + 1 < route_b.size();
        case 5:
            return pos_a == 0 && pos_b == 0;
        case 6:
            return pos_a > 0 && pos_a + 1 == route_a.size() && pos_b == 0;
        case 7:
            return pos_a == 0 && pos_b > 0 && pos_b + 1 == route_b.size();
        case 8:
        case 9:
            return pos_a == 0 && pos_b + 1 < route_b.size();
        case 10:
        case 11:
            return pos_b == 0 && pos_a + 1 < route_a.size();
        case 12:
        case 13:
        case 14:
        case 15:
            return pos_a + 1 < route_a.size();
        default:
            return false;
        }
    }

    const Node lo = std::min(pos_a, pos_b);
    const Node hi = std::max(pos_a, pos_b);
    switch (sub_step) {
    case 0:
        return !(lo == 0 && hi + 1 == route_a.size());
    case 1:
        return pos_b != pos_a && pos_b != pos_a + 1;
    case 2:
        return pos_b != pos_a && pos_b + 1 != pos_a;
    case 3:
        return lo + 1 < hi;
    case 4:
    case 5:
        return pos_a + 1 < route_a.size() && (pos_b < pos_a || pos_b > pos_a + 2);
    case 6:
    case 7:
        return pos_a + 1 < route_a.size() && (pos_b + 1 < pos_a || pos_b + 1 > pos_a + 2);
    default:
        return false;
    }
}

void LocalSearch::seek() {
    if (inst_.nodes.size() <= 2) {
        done_ = true;
        return;
    }
    const Node num_customers = inst_.nodes.size() - 1;
    while (!done_) {
        if (neighbor_idx_ == 0 && sub_step_ == 0) {
            customer_scan_start_ = move_clock_;
        }
        if (neighbor_idx_ >= neighbors_[customer_].size()) {
            cust_tested_[customer_] = customer_scan_start_;
            if (move_clock_ == customer_scan_start_) {
                ++stale_customers_;
                if (stale_customers_ >= num_customers) {
                    done_ = true;
                    return;
                }
            } else {
                stale_customers_ = 0;
            }
            customer_ = (customer_ < num_customers) ? (customer_ + 1) : Node{1};
            neighbor_idx_ = 0;
            sub_step_ = 0;
            continue;
        }

        const Node b = neighbors_[customer_][neighbor_idx_];
        const Node r_a = location_[customer_].route;
        const Node r_b = location_[b].route;
        if (std::max(route_mod_[r_a], route_mod_[r_b]) <= cust_tested_[customer_]) {
            ++neighbor_idx_;
            sub_step_ = 0;
            continue;
        }

        const int limit = max_substeps(r_a == r_b, mode_);
        while (sub_step_ < limit && !is_substep_applicable(customer_, b, sub_step_)) {
            ++sub_step_;
        }
        if (sub_step_ >= limit) {
            ++neighbor_idx_;
            sub_step_ = 0;
            continue;
        }
        return;
    }
}

Cost LocalSearch::try_inter_relocate(Node a, Node b, bool after) {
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

    const Node insert_pos = pos_b + (after ? 1 : 0);
    const Node left_b = prev_node(dst, insert_pos);
    const Node right_b = insert_pos < dst.size() ? dst[insert_pos] : Node{0};

    const Cost removed = inst_.dist(prev_a, a) + inst_.dist(a, next_a) + inst_.dist(left_b, right_b);
    const Cost added = inst_.dist(prev_a, next_a) + inst_.dist(left_b, a) + inst_.dist(a, right_b);
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        dst.insert(dst.begin() + static_cast<std::ptrdiff_t>(insert_pos), a);
        src.erase(src.begin() + static_cast<std::ptrdiff_t>(pos_a));
        rebuild_route(dst_idx);
        if (src.empty()) {
            remove_empty_route(src_idx);
        } else {
            rebuild_route(src_idx);
        }
    }
    return delta;
}

Cost LocalSearch::try_inter_swap(Node a, Node b) {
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
        ++move_clock_;
        std::swap(route_a[pos_a], route_b[pos_b]);
        rebuild_route(idx_a);
        rebuild_route(idx_b);
    }
    return delta;
}

Cost LocalSearch::try_two_opt_star_cut(Node a, Node b, bool reverse_join) {
    const auto [r_a, pos_a] = location_[a];
    const auto [r_b, pos_b] = location_[b];
    const auto& route_a = sol_.routes[r_a];
    const auto& route_b = sol_.routes[r_b];

    const Cost pref_a = prefix_loads_[r_a][pos_a];
    const Cost suf_a = loads_[r_a] - pref_a;
    const Cost pref_b = prefix_loads_[r_b][pos_b];
    const Cost suf_b = loads_[r_b] - pref_b;

    if (!reverse_join) {
        if (pref_a + suf_b > inst_.capacity || pref_b + suf_a > inst_.capacity) {
            return 0;
        }
    } else {
        if (pref_a + pref_b > inst_.capacity || suf_a + suf_b > inst_.capacity) {
            return 0;
        }
    }

    const Node next_a = next_node(route_a, pos_a);
    const Node next_b = next_node(route_b, pos_b);
    const Cost removed = inst_.dist(a, next_a) + inst_.dist(b, next_b);
    const Cost added = reverse_join
        ? (inst_.dist(a, b) + inst_.dist(next_a, next_b))
        : (inst_.dist(a, next_b) + inst_.dist(b, next_a));
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        Route new_a;
        Route new_b;
        if (!reverse_join) {
            new_a.reserve(pos_a + 1 + (route_b.size() - pos_b - 1));
            new_a.insert(new_a.end(), route_a.begin(),
                         route_a.begin() + static_cast<std::ptrdiff_t>(pos_a + 1));
            new_a.insert(new_a.end(), route_b.begin() + static_cast<std::ptrdiff_t>(pos_b + 1),
                         route_b.end());

            new_b.reserve(pos_b + 1 + (route_a.size() - pos_a - 1));
            new_b.insert(new_b.end(), route_b.begin(),
                         route_b.begin() + static_cast<std::ptrdiff_t>(pos_b + 1));
            new_b.insert(new_b.end(), route_a.begin() + static_cast<std::ptrdiff_t>(pos_a + 1),
                         route_a.end());
        } else {
            new_a.reserve(pos_a + 1 + pos_b + 1);
            new_a.insert(new_a.end(), route_a.begin(),
                         route_a.begin() + static_cast<std::ptrdiff_t>(pos_a + 1));
            for (Node i = pos_b + 1; i > 0; --i) {
                new_a.push_back(route_b[i - 1]);
            }

            new_b.reserve((route_a.size() - pos_a - 1) + (route_b.size() - pos_b - 1));
            for (Node i = route_a.size(); i > pos_a + 1; --i) {
                new_b.push_back(route_a[i - 1]);
            }
            new_b.insert(new_b.end(), route_b.begin() + static_cast<std::ptrdiff_t>(pos_b + 1),
                         route_b.end());
        }
        sol_.routes[r_a] = std::move(new_a);
        sol_.routes[r_b] = std::move(new_b);
        rebuild_route(r_a);
        if (sol_.routes[r_b].empty()) {
            remove_empty_route(r_b);
        } else {
            rebuild_route(r_b);
        }
    }
    return delta;
}

Cost LocalSearch::try_two_opt_star_head_head(Node a, Node b) {
    const Node r_a = location_[a].route;
    const Node r_b = location_[b].route;
    if (loads_[r_a] + loads_[r_b] > inst_.capacity) {
        return 0;
    }

    const Cost delta = inst_.dist(a, b) - (inst_.dist(0, a) + inst_.dist(0, b));
    if (delta < 0) {
        ++move_clock_;
        auto& route_a = sol_.routes[r_a];
        const auto& route_b = sol_.routes[r_b];
        std::reverse(route_a.begin(), route_a.end());
        route_a.insert(route_a.end(), route_b.begin(), route_b.end());
        rebuild_route(r_a);
        remove_empty_route(r_b);
    }
    return delta;
}

Cost LocalSearch::try_two_opt_star_tail_head(Node first, Node second) {
    const Node r_first = location_[first].route;
    const Node r_second = location_[second].route;
    if (loads_[r_first] + loads_[r_second] > inst_.capacity) {
        return 0;
    }

    const Cost delta = inst_.dist(first, second) - (inst_.dist(first, 0) + inst_.dist(0, second));
    if (delta < 0) {
        ++move_clock_;
        auto& route_first = sol_.routes[r_first];
        const auto& route_second = sol_.routes[r_second];
        route_first.insert(route_first.end(), route_second.begin(), route_second.end());
        rebuild_route(r_first);
        remove_empty_route(r_second);
    }
    return delta;
}

Cost LocalSearch::try_two_opt_star_depot_cut(Node depot_head_cust, Node cut_cust, bool reverse_join) {
    const Node r_head = location_[depot_head_cust].route;
    const auto [r_cut, pos_cut] = location_[cut_cust];
    const auto& route_head = sol_.routes[r_head];
    const auto& route_cut = sol_.routes[r_cut];

    const Cost pref_cut = prefix_loads_[r_cut][pos_cut];
    const Cost suf_cut = loads_[r_cut] - pref_cut;

    if (!reverse_join) {
        if (pref_cut + loads_[r_head] > inst_.capacity) {
            return 0;
        }
    } else {
        if (loads_[r_head] + suf_cut > inst_.capacity) {
            return 0;
        }
    }

    const Node next_cut = route_cut[pos_cut + 1];
    const Cost removed = inst_.dist(0, depot_head_cust) + inst_.dist(cut_cust, next_cut);
    const Cost added = reverse_join
        ? (inst_.dist(cut_cust, 0) + inst_.dist(depot_head_cust, next_cut))
        : (inst_.dist(cut_cust, depot_head_cust) + inst_.dist(0, next_cut));
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        if (!reverse_join) {
            Route merged;
            merged.reserve(pos_cut + 1 + route_head.size());
            merged.insert(merged.end(), route_cut.begin(),
                          route_cut.begin() + static_cast<std::ptrdiff_t>(pos_cut + 1));
            merged.insert(merged.end(), route_head.begin(), route_head.end());

            Route tail(route_cut.begin() + static_cast<std::ptrdiff_t>(pos_cut + 1), route_cut.end());
            sol_.routes[r_head] = std::move(merged);
            sol_.routes[r_cut] = std::move(tail);
        } else {
            Route new_head;
            new_head.reserve(route_head.size() + (route_cut.size() - pos_cut - 1));
            new_head.insert(new_head.end(), route_head.rbegin(), route_head.rend());
            new_head.insert(new_head.end(), route_cut.begin() + static_cast<std::ptrdiff_t>(pos_cut + 1),
                            route_cut.end());

            sol_.routes[r_head] = std::move(new_head);
            sol_.routes[r_cut].resize(pos_cut + 1);
        }
        rebuild_route(r_head);
        rebuild_route(r_cut);
    }
    return delta;
}

Cost LocalSearch::try_inter_or_opt2(Node a, Node b, bool after, bool reverse_seg) {
    const auto [src_idx, pos_a] = location_[a];
    const auto [dst_idx, pos_b] = location_[b];
    auto& src = sol_.routes[src_idx];
    auto& dst = sol_.routes[dst_idx];
    const Node a2 = src[pos_a + 1];
    const Cost seg_demand = inst_.nodes[a].demand + inst_.nodes[a2].demand;
    if (seg_demand > inst_.capacity - loads_[dst_idx]) {
        return 0;
    }

    const Node prev_a = prev_node(src, pos_a);
    const Node next_a2 = next_node(src, pos_a + 1);
    const Node insert_pos = pos_b + (after ? 1 : 0);
    const Node left_b = prev_node(dst, insert_pos);
    const Node right_b = insert_pos < dst.size() ? dst[insert_pos] : Node{0};

    const Node first_in = reverse_seg ? a2 : a;
    const Node second_in = reverse_seg ? a : a2;

    const Cost removed = inst_.dist(prev_a, a) + inst_.dist(a2, next_a2) + inst_.dist(left_b, right_b);
    const Cost added = inst_.dist(prev_a, next_a2) + inst_.dist(left_b, first_in) +
                       inst_.dist(second_in, right_b);
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        const Node pair_vals[2] = {first_in, second_in};
        dst.insert(dst.begin() + static_cast<std::ptrdiff_t>(insert_pos), pair_vals, pair_vals + 2);
        src.erase(src.begin() + static_cast<std::ptrdiff_t>(pos_a),
                  src.begin() + static_cast<std::ptrdiff_t>(pos_a + 2));
        rebuild_route(dst_idx);
        if (src.empty()) {
            remove_empty_route(src_idx);
        } else {
            rebuild_route(src_idx);
        }
    }
    return delta;
}

Cost LocalSearch::try_intra_two_opt(Node a, Node b) {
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
        ++move_clock_;
        std::reverse(route.begin() + static_cast<std::ptrdiff_t>(lo),
                     route.begin() + static_cast<std::ptrdiff_t>(hi + 1));
        rebuild_route(route_idx);
    }
    return delta;
}

Cost LocalSearch::try_intra_relocate(Node a, Node b, bool after) {
    const auto [route_idx, pos_a] = location_[a];
    const Node pos_b = location_[b].pos;
    auto& route = sol_.routes[route_idx];

    const Node insert_pos = pos_b + (after ? 1 : 0);
    const Node prev_a = prev_node(route, pos_a);
    const Node next_a = next_node(route, pos_a);
    const Node left_b = prev_node(route, insert_pos);
    const Node right_b = insert_pos < route.size() ? route[insert_pos] : Node{0};

    const Cost removed = inst_.dist(prev_a, a) + inst_.dist(a, next_a) + inst_.dist(left_b, right_b);
    const Cost added = inst_.dist(prev_a, next_a) + inst_.dist(left_b, a) + inst_.dist(a, right_b);
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        if (insert_pos < pos_a) {
            std::rotate(route.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                        route.begin() + static_cast<std::ptrdiff_t>(pos_a),
                        route.begin() + static_cast<std::ptrdiff_t>(pos_a + 1));
        } else {
            std::rotate(route.begin() + static_cast<std::ptrdiff_t>(pos_a),
                        route.begin() + static_cast<std::ptrdiff_t>(pos_a + 1),
                        route.begin() + static_cast<std::ptrdiff_t>(insert_pos));
        }
        rebuild_route(route_idx);
    }
    return delta;
}

Cost LocalSearch::try_intra_swap(Node a, Node b) {
    const auto [route_idx, pos_a] = location_[a];
    const Node pos_b = location_[b].pos;
    auto& route = sol_.routes[route_idx];

    const Node lo = std::min(pos_a, pos_b);
    const Node hi = std::max(pos_a, pos_b);
    const Node u = route[lo];
    const Node v = route[hi];
    const Node prev_lo = prev_node(route, lo);
    const Node next_lo = route[lo + 1];
    const Node prev_hi = route[hi - 1];
    const Node next_hi = next_node(route, hi);

    const Cost removed = inst_.dist(prev_lo, u) + inst_.dist(u, next_lo) +
                         inst_.dist(prev_hi, v) + inst_.dist(v, next_hi);
    const Cost added = inst_.dist(prev_lo, v) + inst_.dist(v, next_lo) +
                       inst_.dist(prev_hi, u) + inst_.dist(u, next_hi);
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        std::swap(route[lo], route[hi]);
        rebuild_route(route_idx);
    }
    return delta;
}

Cost LocalSearch::try_intra_or_opt2(Node a, Node b, bool after, bool reverse_seg) {
    const auto [route_idx, pos_a] = location_[a];
    const Node pos_b = location_[b].pos;
    auto& route = sol_.routes[route_idx];
    const Node a2 = route[pos_a + 1];
    const Node insert_pos = pos_b + (after ? 1 : 0);

    const Node prev_a = prev_node(route, pos_a);
    const Node next_a2 = next_node(route, pos_a + 1);
    const Node left_b = prev_node(route, insert_pos);
    const Node right_b = insert_pos < route.size() ? route[insert_pos] : Node{0};

    const Node first_in = reverse_seg ? a2 : a;
    const Node second_in = reverse_seg ? a : a2;

    const Cost removed = inst_.dist(prev_a, a) + inst_.dist(a2, next_a2) + inst_.dist(left_b, right_b);
    const Cost added = inst_.dist(prev_a, next_a2) + inst_.dist(left_b, first_in) +
                       inst_.dist(second_in, right_b);
    const Cost delta = added - removed;

    if (delta < 0) {
        ++move_clock_;
        if (reverse_seg) {
            std::swap(route[pos_a], route[pos_a + 1]);
        }
        if (insert_pos < pos_a) {
            std::rotate(route.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                        route.begin() + static_cast<std::ptrdiff_t>(pos_a),
                        route.begin() + static_cast<std::ptrdiff_t>(pos_a + 2));
        } else {
            std::rotate(route.begin() + static_cast<std::ptrdiff_t>(pos_a),
                        route.begin() + static_cast<std::ptrdiff_t>(pos_a + 2),
                        route.begin() + static_cast<std::ptrdiff_t>(insert_pos));
        }
        rebuild_route(route_idx);
    }
    return delta;
}

Cost LocalSearch::eval_and_apply_substep(Node a, Node b, int sub_step) {
    const bool same_route = (location_[a].route == location_[b].route);
    if (!same_route) {
        switch (sub_step) {
        case 0: return try_inter_relocate(a, b, false);
        case 1: return try_inter_relocate(a, b, true);
        case 2: return try_inter_swap(a, b);
        case 3: return try_two_opt_star_cut(a, b, false);
        case 4: return try_two_opt_star_cut(a, b, true);
        case 5: return try_two_opt_star_head_head(a, b);
        case 6: return try_two_opt_star_tail_head(a, b);
        case 7: return try_two_opt_star_tail_head(b, a);
        case 8: return try_two_opt_star_depot_cut(a, b, false);
        case 9: return try_two_opt_star_depot_cut(a, b, true);
        case 10: return try_two_opt_star_depot_cut(b, a, false);
        case 11: return try_two_opt_star_depot_cut(b, a, true);
        case 12: return try_inter_or_opt2(a, b, false, false);
        case 13: return try_inter_or_opt2(a, b, false, true);
        case 14: return try_inter_or_opt2(a, b, true, false);
        case 15: return try_inter_or_opt2(a, b, true, true);
        default: return 0;
        }
    }

    switch (sub_step) {
    case 0: return try_intra_two_opt(a, b);
    case 1: return try_intra_relocate(a, b, false);
    case 2: return try_intra_relocate(a, b, true);
    case 3: return try_intra_swap(a, b);
    case 4: return try_intra_or_opt2(a, b, false, false);
    case 5: return try_intra_or_opt2(a, b, false, true);
    case 6: return try_intra_or_opt2(a, b, true, false);
    case 7: return try_intra_or_opt2(a, b, true, true);
    default: return 0;
    }
}

bool LocalSearch::advance() {
    if (done_) {
        return false;
    }

    const Node a = customer_;
    const Node b = neighbors_[customer_][neighbor_idx_];
    const bool same_route = (location_[a].route == location_[b].route);
    ++evaluated_;

    const Cost delta = eval_and_apply_substep(a, b, sub_step_);
    if (delta < 0) {
        sol_.cost += delta;
        stale_customers_ = 0;
        ++neighbor_idx_;
        sub_step_ = 0;
    } else {
        ++sub_step_;
        if (sub_step_ >= max_substeps(same_route, mode_)) {
            ++neighbor_idx_;
            sub_step_ = 0;
        }
    }

    seek();
    return true;
}

void LocalSearch::run(std::uint64_t eval_cap, const Stop& stop,
                      const std::function<void(const Solution&)>& on_improve) {
    const bool has_cap = eval_cap > 0;
    while (!done_ && (!has_cap || evaluated_ < eval_cap) && !(stop && stop())) {
        const Cost prev_cost = sol_.cost;
        if (!advance()) {
            break;
        }
        if (sol_.cost < prev_cost && on_improve) {
            on_improve(sol_);
        }
    }
}

} // namespace cvrp
