#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace cvrp {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr Cost kPenaltyScale = 1024;
constexpr Node kReplaceSlot = std::numeric_limits<Node>::max();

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

Cost total_excess_load(const Instance& inst, const Solution& sol) {
    Cost total = 0;
    for (const auto& route : sol.routes) {
        Cost load = 0;
        for (const Node v : route) {
            load += inst.nodes[v].demand;
        }
        if (load > inst.capacity) {
            total += load - inst.capacity;
        }
    }
    return total;
}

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
                         LSMode mode, double capacity_penalty)
    : inst_(inst),
      neighbors_(neighbors),
      sol_(std::move(initial)),
      mode_(mode),
      location_(inst.nodes.size()) {
    if (std::isfinite(capacity_penalty) && capacity_penalty > 0.0) {
        const long long scaled = std::llround(capacity_penalty * static_cast<double>(kPenaltyScale));
        penalty_scaled_ = std::max<Cost>(1, static_cast<Cost>(scaled));
        const Cost slack = std::max<Cost>(1, inst_.capacity / 2);
        max_load_ = (inst_.capacity <= std::numeric_limits<Cost>::max() - slack)
            ? (inst_.capacity + slack)
            : std::numeric_limits<Cost>::max();
    } else {
        penalty_scaled_ = 0;
        max_load_ = inst_.capacity;
    }

    if (mode_ == LSMode::SwapStar) {
        compute_polar_angles();
    }
    init_state();
    seek();
}

Cost LocalSearch::penalized_delta(Cost delta_dist, Cost delta_excess) const {
    if (penalty_scaled_ == 0) {
        return delta_dist;
    }
    return delta_dist * kPenaltyScale + delta_excess * penalty_scaled_;
}

void LocalSearch::compute_polar_angles() {
    const Node n = inst_.nodes.size();
    polar_angle_.assign(n, 0);
    if (n <= 1) {
        return;
    }
    const double x0 = static_cast<double>(inst_.nodes[0].x);
    const double y0 = static_cast<double>(inst_.nodes[0].y);
    for (Node v = 1; v < n; ++v) {
        const double dx = static_cast<double>(inst_.nodes[v].x) - x0;
        const double dy = static_cast<double>(inst_.nodes[v].y) - y0;
        if (dx == 0.0 && dy == 0.0) {
            polar_angle_[v] = 0;
            continue;
        }
        double angle = std::atan2(dy, dx);
        if (angle < 0.0) {
            angle += 2.0 * kPi;
        }
        const long long quantized = std::llround((angle / (2.0 * kPi)) * 65536.0);
        polar_angle_[v] = static_cast<std::uint16_t>(quantized & 65535LL);
    }
}

LocalSearch::Sector LocalSearch::compute_route_sector(const Route& route) const {
    if (route.empty()) {
        return {};
    }
    Sector sec{polar_angle_[route[0]], polar_angle_[route[0]]};
    for (std::size_t idx = 1; idx < route.size(); ++idx) {
        const std::uint16_t p = polar_angle_[route[idx]];
        const std::uint16_t span = static_cast<std::uint16_t>(sec.end - sec.start);
        const std::uint16_t from_start = static_cast<std::uint16_t>(p - sec.start);
        if (from_start > span) {
            const std::uint16_t ext_end = static_cast<std::uint16_t>(p - sec.end);
            const std::uint16_t ext_start = static_cast<std::uint16_t>(sec.start - p);
            if (ext_end <= ext_start) {
                sec.end = p;
            } else {
                sec.start = p;
            }
        }
    }
    return sec;
}

bool LocalSearch::sectors_overlap(Sector a, Sector b) {
    const auto enclosed = [](std::uint16_t p, Sector s) {
        return static_cast<std::uint16_t>(p - s.start) <= static_cast<std::uint16_t>(s.end - s.start);
    };
    return enclosed(a.start, b) || enclosed(b.start, a);
}

void LocalSearch::init_state() {
    const Node num_routes = sol_.routes.size();
    loads_.assign(num_routes, 0);
    prefix_loads_.resize(num_routes);
    route_mod_.assign(num_routes, 1);
    cust_tested_.assign(inst_.nodes.size(), 0);
    if (mode_ == LSMode::SwapStar) {
        route_sector_.resize(num_routes);
        route_ss_tested_.assign(num_routes, 0);
        route_ss_mark_.assign(num_routes, 0);
    }

    move_clock_ = 1;
    customer_scan_start_ = 1;
    stale_customers_ = 0;
    customer_ = 1;
    neighbor_idx_ = 0;
    sub_step_ = 0;
    in_swap_star_ = false;
    ss_r1_ = 0;
    ss_cand_idx_ = 0;
    ss_candidates_.clear();
    ss_scan_start_ = 1;
    route_ss_stamp_ = 0;
    excess_load_ = 0;
    done_ = (inst_.nodes.size() <= 2);

    for (Node r = 0; r < num_routes; ++r) {
        rebuild_route(r);
        excess_load_ += excess_of(loads_[r]);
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
    if (mode_ == LSMode::SwapStar) {
        route_sector_[r] = compute_route_sector(route);
    }
}

void LocalSearch::remove_empty_route(Node r) {
    const Node last = sol_.routes.size() - 1;
    if (r != last) {
        sol_.routes[r] = std::move(sol_.routes[last]);
        loads_[r] = loads_[last];
        prefix_loads_[r] = std::move(prefix_loads_[last]);
        route_mod_[r] = route_mod_[last];
        if (mode_ == LSMode::SwapStar) {
            route_sector_[r] = route_sector_[last];
            route_ss_tested_[r] = 0;
        }
        for (Node p = 0; p < sol_.routes[r].size(); ++p) {
            location_[sol_.routes[r][p]].route = r;
        }
    }
    sol_.routes.pop_back();
    loads_.pop_back();
    prefix_loads_.pop_back();
    route_mod_.pop_back();
    if (mode_ == LSMode::SwapStar) {
        route_sector_.pop_back();
        route_ss_tested_.pop_back();
        route_ss_mark_.pop_back();
    }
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

void LocalSearch::build_swap_star_candidates(Node r1) {
    ss_candidates_.clear();
    ss_cand_idx_ = 0;
    const Node num_routes = sol_.routes.size();
    if (r1 >= num_routes) {
        return;
    }
    if (route_ss_mark_.size() < num_routes) {
        route_ss_mark_.assign(num_routes, 0);
    }
    ++route_ss_stamp_;
    if (route_ss_stamp_ == 0) {
        std::fill(route_ss_mark_.begin(), route_ss_mark_.end(), 0);
        route_ss_stamp_ = 1;
    }
    route_ss_mark_[r1] = route_ss_stamp_;
    const std::uint64_t tested = route_ss_tested_[r1];
    const std::uint64_t mod_r1 = route_mod_[r1];
    const Sector sec_r1 = route_sector_[r1];

    for (const Node u : sol_.routes[r1]) {
        for (const Node b : neighbors_[u]) {
            const Node r2 = location_[b].route;
            if (route_ss_mark_[r2] == route_ss_stamp_) {
                continue;
            }
            route_ss_mark_[r2] = route_ss_stamp_;
            if (sectors_overlap(sec_r1, route_sector_[r2]) &&
                std::max(mod_r1, route_mod_[r2]) > tested) {
                ss_candidates_.push_back(r2);
            }
        }
    }
}

void LocalSearch::seek_swap_star() {
    const Node num_routes = sol_.routes.size();
    while (ss_r1_ < num_routes) {
        if (ss_cand_idx_ < ss_candidates_.size()) {
            const Node r2 = ss_candidates_[ss_cand_idx_];
            if (r2 < num_routes && r2 != ss_r1_ &&
                sectors_overlap(route_sector_[ss_r1_], route_sector_[r2]) &&
                std::max(route_mod_[ss_r1_], route_mod_[r2]) > route_ss_tested_[ss_r1_]) {
                return;
            }
            ++ss_cand_idx_;
            continue;
        }
        route_ss_tested_[ss_r1_] = ss_scan_start_;
        ++ss_r1_;
        if (ss_r1_ < num_routes) {
            ss_scan_start_ = move_clock_;
            build_swap_star_candidates(ss_r1_);
        }
    }
    in_swap_star_ = false;
    done_ = true;
}

void LocalSearch::seek() {
    if (inst_.nodes.size() <= 2) {
        done_ = true;
        return;
    }
    if (in_swap_star_) {
        seek_swap_star();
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
                    if (mode_ == LSMode::SwapStar && sol_.routes.size() >= 2) {
                        in_swap_star_ = true;
                        ss_r1_ = 0;
                        ss_scan_start_ = move_clock_;
                        build_swap_star_candidates(0);
                        seek_swap_star();
                        return;
                    }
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

LocalSearch::MoveResult LocalSearch::try_inter_relocate(Node a, Node b, bool after) {
    const auto [src_idx, pos_a] = location_[a];
    const auto [dst_idx, pos_b] = location_[b];
    const Cost demand_a = inst_.nodes[a].demand;
    const Cost new_load_src = loads_[src_idx] - demand_a;
    const Cost new_load_dst = loads_[dst_idx] + demand_a;
    if (new_load_dst > max_load_ ||
        would_collapse_to_single_overloaded(new_load_src, new_load_dst)) {
        return {};
    }

    const Cost delta_excess =
        (excess_of(new_load_src) + excess_of(new_load_dst)) -
        (excess_of(loads_[src_idx]) + excess_of(loads_[dst_idx]));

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

    if (penalized_delta(delta, delta_excess) < 0) {
        ++move_clock_;
        dst.insert(dst.begin() + static_cast<std::ptrdiff_t>(insert_pos), a);
        src.erase(src.begin() + static_cast<std::ptrdiff_t>(pos_a));
        rebuild_route(dst_idx);
        if (src.empty()) {
            remove_empty_route(src_idx);
        } else {
            rebuild_route(src_idx);
        }
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_inter_swap(Node a, Node b) {
    const auto [idx_a, pos_a] = location_[a];
    const auto [idx_b, pos_b] = location_[b];
    const Cost demand_a = inst_.nodes[a].demand;
    const Cost demand_b = inst_.nodes[b].demand;
    const Cost new_load_a = loads_[idx_a] - demand_a + demand_b;
    const Cost new_load_b = loads_[idx_b] - demand_b + demand_a;
    if (new_load_a > max_load_ || new_load_b > max_load_ ||
        would_collapse_to_single_overloaded(new_load_a, new_load_b)) {
        return {};
    }

    const Cost delta_excess =
        (excess_of(new_load_a) + excess_of(new_load_b)) -
        (excess_of(loads_[idx_a]) + excess_of(loads_[idx_b]));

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

    if (penalized_delta(delta, delta_excess) < 0) {
        ++move_clock_;
        std::swap(route_a[pos_a], route_b[pos_b]);
        rebuild_route(idx_a);
        rebuild_route(idx_b);
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_two_opt_star_cut(Node a, Node b, bool reverse_join) {
    const auto [r_a, pos_a] = location_[a];
    const auto [r_b, pos_b] = location_[b];
    const auto& route_a = sol_.routes[r_a];
    const auto& route_b = sol_.routes[r_b];

    const Cost pref_a = prefix_loads_[r_a][pos_a];
    const Cost suf_a = loads_[r_a] - pref_a;
    const Cost pref_b = prefix_loads_[r_b][pos_b];
    const Cost suf_b = loads_[r_b] - pref_b;

    const Cost new_load_a = reverse_join ? (pref_a + pref_b) : (pref_a + suf_b);
    const Cost new_load_b = reverse_join ? (suf_a + suf_b) : (pref_b + suf_a);
    if (new_load_a > max_load_ || new_load_b > max_load_ ||
        would_collapse_to_single_overloaded(new_load_a, new_load_b)) {
        return {};
    }

    const Cost delta_excess =
        (excess_of(new_load_a) + excess_of(new_load_b)) -
        (excess_of(loads_[r_a]) + excess_of(loads_[r_b]));

    const Node next_a = next_node(route_a, pos_a);
    const Node next_b = next_node(route_b, pos_b);
    const Cost removed = inst_.dist(a, next_a) + inst_.dist(b, next_b);
    const Cost added = reverse_join
        ? (inst_.dist(a, b) + inst_.dist(next_a, next_b))
        : (inst_.dist(a, next_b) + inst_.dist(b, next_a));
    const Cost delta = added - removed;

    if (penalized_delta(delta, delta_excess) < 0) {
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
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_two_opt_star_head_head(Node a, Node b) {
    const Node r_a = location_[a].route;
    const Node r_b = location_[b].route;
    const Cost merged_load = loads_[r_a] + loads_[r_b];
    if (merged_load > max_load_ || would_collapse_to_single_overloaded(merged_load, 0)) {
        return {};
    }

    const Cost delta_excess =
        excess_of(merged_load) - (excess_of(loads_[r_a]) + excess_of(loads_[r_b]));
    const Cost delta = inst_.dist(a, b) - (inst_.dist(0, a) + inst_.dist(0, b));
    if (penalized_delta(delta, delta_excess) < 0) {
        ++move_clock_;
        auto& route_a = sol_.routes[r_a];
        const auto& route_b = sol_.routes[r_b];
        std::reverse(route_a.begin(), route_a.end());
        route_a.insert(route_a.end(), route_b.begin(), route_b.end());
        rebuild_route(r_a);
        remove_empty_route(r_b);
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_two_opt_star_tail_head(Node first, Node second) {
    const Node r_first = location_[first].route;
    const Node r_second = location_[second].route;
    const Cost merged_load = loads_[r_first] + loads_[r_second];
    if (merged_load > max_load_ || would_collapse_to_single_overloaded(merged_load, 0)) {
        return {};
    }

    const Cost delta_excess =
        excess_of(merged_load) - (excess_of(loads_[r_first]) + excess_of(loads_[r_second]));
    const Cost delta = inst_.dist(first, second) - (inst_.dist(first, 0) + inst_.dist(0, second));
    if (penalized_delta(delta, delta_excess) < 0) {
        ++move_clock_;
        auto& route_first = sol_.routes[r_first];
        const auto& route_second = sol_.routes[r_second];
        route_first.insert(route_first.end(), route_second.begin(), route_second.end());
        rebuild_route(r_first);
        remove_empty_route(r_second);
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_two_opt_star_depot_cut(Node depot_head_cust, Node cut_cust,
                                                                 bool reverse_join) {
    const Node r_head = location_[depot_head_cust].route;
    const auto [r_cut, pos_cut] = location_[cut_cust];
    const auto& route_head = sol_.routes[r_head];
    const auto& route_cut = sol_.routes[r_cut];

    const Cost pref_cut = prefix_loads_[r_cut][pos_cut];
    const Cost suf_cut = loads_[r_cut] - pref_cut;

    const Cost new_load_head = reverse_join ? (loads_[r_head] + suf_cut) : (pref_cut + loads_[r_head]);
    const Cost new_load_cut = reverse_join ? pref_cut : suf_cut;
    if (new_load_head > max_load_ || new_load_cut > max_load_) {
        return {};
    }

    const Cost delta_excess =
        (excess_of(new_load_head) + excess_of(new_load_cut)) -
        (excess_of(loads_[r_head]) + excess_of(loads_[r_cut]));

    const Node next_cut = route_cut[pos_cut + 1];
    const Cost removed = inst_.dist(0, depot_head_cust) + inst_.dist(cut_cust, next_cut);
    const Cost added = reverse_join
        ? (inst_.dist(cut_cust, 0) + inst_.dist(depot_head_cust, next_cut))
        : (inst_.dist(cut_cust, depot_head_cust) + inst_.dist(0, next_cut));
    const Cost delta = added - removed;

    if (penalized_delta(delta, delta_excess) < 0) {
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
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_inter_or_opt2(Node a, Node b, bool after, bool reverse_seg) {
    const auto [src_idx, pos_a] = location_[a];
    const auto [dst_idx, pos_b] = location_[b];
    auto& src = sol_.routes[src_idx];
    auto& dst = sol_.routes[dst_idx];
    const Node a2 = src[pos_a + 1];
    const Cost seg_demand = inst_.nodes[a].demand + inst_.nodes[a2].demand;
    const Cost new_load_src = loads_[src_idx] - seg_demand;
    const Cost new_load_dst = loads_[dst_idx] + seg_demand;
    if (new_load_dst > max_load_ ||
        would_collapse_to_single_overloaded(new_load_src, new_load_dst)) {
        return {};
    }

    const Cost delta_excess =
        (excess_of(new_load_src) + excess_of(new_load_dst)) -
        (excess_of(loads_[src_idx]) + excess_of(loads_[dst_idx]));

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

    if (penalized_delta(delta, delta_excess) < 0) {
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
        return {true, delta, delta_excess};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_intra_two_opt(Node a, Node b) {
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

    if (penalized_delta(delta, 0) < 0) {
        ++move_clock_;
        std::reverse(route.begin() + static_cast<std::ptrdiff_t>(lo),
                     route.begin() + static_cast<std::ptrdiff_t>(hi + 1));
        rebuild_route(route_idx);
        return {true, delta, 0};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_intra_relocate(Node a, Node b, bool after) {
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

    if (penalized_delta(delta, 0) < 0) {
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
        return {true, delta, 0};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_intra_swap(Node a, Node b) {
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

    if (penalized_delta(delta, 0) < 0) {
        ++move_clock_;
        std::swap(route[lo], route[hi]);
        rebuild_route(route_idx);
        return {true, delta, 0};
    }
    return {};
}

LocalSearch::MoveResult LocalSearch::try_intra_or_opt2(Node a, Node b, bool after, bool reverse_seg) {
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

    if (penalized_delta(delta, 0) < 0) {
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
        return {true, delta, 0};
    }
    return {};
}

bool LocalSearch::try_swap_star_pair(Node r1, Node r2) {
    auto& route1 = sol_.routes[r1];
    auto& route2 = sol_.routes[r2];
    const Node L1 = route1.size();
    const Node L2 = route2.size();
    if (L1 == 0 || L2 == 0) {
        return false;
    }

    ss_rem_u_.resize(L1);
    ss_top3_u_.assign(L1, Top3Insert{});
    for (Node i = 0; i < L1; ++i) {
        const Node u = route1[i];
        const Node pu = prev_node(route1, i);
        const Node nu = next_node(route1, i);
        ss_rem_u_[i] = inst_.dist(pu, nu) - inst_.dist(pu, u) - inst_.dist(u, nu);

        for (Node slot = 0; slot <= L2; ++slot) {
            const Node left = (slot > 0) ? route2[slot - 1] : Node{0};
            const Node right = (slot < L2) ? route2[slot] : Node{0};
            const Cost ins = inst_.dist(left, u) + inst_.dist(u, right) - inst_.dist(left, right);
            ss_top3_u_[i].push(ins, slot);
        }
    }

    ss_rem_v_.resize(L2);
    ss_top3_v_.assign(L2, Top3Insert{});
    for (Node j = 0; j < L2; ++j) {
        const Node v = route2[j];
        const Node pv = prev_node(route2, j);
        const Node nv = next_node(route2, j);
        ss_rem_v_[j] = inst_.dist(pv, nv) - inst_.dist(pv, v) - inst_.dist(v, nv);

        for (Node slot = 0; slot <= L1; ++slot) {
            const Node left = (slot > 0) ? route1[slot - 1] : Node{0};
            const Node right = (slot < L1) ? route1[slot] : Node{0};
            const Cost ins = inst_.dist(left, v) + inst_.dist(v, right) - inst_.dist(left, right);
            ss_top3_v_[j].push(ins, slot);
        }
    }

    const Cost load1 = loads_[r1];
    const Cost load2 = loads_[r2];
    const Cost old_exc = excess_of(load1) + excess_of(load2);

    Cost best_pen = 0;
    Cost best_delta_dist = 0;
    Cost best_delta_exc = 0;
    Node best_i = 0;
    Node best_j = 0;
    Node best_slot_u = kReplaceSlot;
    Node best_slot_v = kReplaceSlot;

    for (Node i = 0; i < L1; ++i) {
        const Node u = route1[i];
        const Cost qu = inst_.nodes[u].demand;
        const Node pu = prev_node(route1, i);
        const Node nu = next_node(route1, i);
        const Cost d_pu_nu = inst_.dist(pu, nu);

        for (Node j = 0; j < L2; ++j) {
            ++evaluated_;
            const Node v = route2[j];
            const Cost qv = inst_.nodes[v].demand;
            const Cost new_load1 = load1 - qu + qv;
            const Cost new_load2 = load2 - qv + qu;
            if (new_load1 > max_load_ || new_load2 > max_load_) {
                continue;
            }

            const Node pv = prev_node(route2, j);
            const Node nv = next_node(route2, j);
            Cost best_ins_u = inst_.dist(pv, u) + inst_.dist(u, nv) - inst_.dist(pv, nv);
            Node slot_u = kReplaceSlot;
            for (int k = 0; k < ss_top3_u_[i].count; ++k) {
                const Node s = ss_top3_u_[i].slot[k];
                if (s != j && s != j + 1) {
                    if (ss_top3_u_[i].cost[k] < best_ins_u) {
                        best_ins_u = ss_top3_u_[i].cost[k];
                        slot_u = s;
                    }
                    break;
                }
            }

            Cost best_ins_v = inst_.dist(pu, v) + inst_.dist(v, nu) - d_pu_nu;
            Node slot_v = kReplaceSlot;
            for (int k = 0; k < ss_top3_v_[j].count; ++k) {
                const Node s = ss_top3_v_[j].slot[k];
                if (s != i && s != i + 1) {
                    if (ss_top3_v_[j].cost[k] < best_ins_v) {
                        best_ins_v = ss_top3_v_[j].cost[k];
                        slot_v = s;
                    }
                    break;
                }
            }

            const Cost delta_dist = ss_rem_u_[i] + best_ins_v + ss_rem_v_[j] + best_ins_u;
            const Cost delta_exc = (excess_of(new_load1) + excess_of(new_load2)) - old_exc;
            const Cost pen = penalized_delta(delta_dist, delta_exc);
            if (pen < best_pen) {
                best_pen = pen;
                best_delta_dist = delta_dist;
                best_delta_exc = delta_exc;
                best_i = i;
                best_j = j;
                best_slot_u = slot_u;
                best_slot_v = slot_v;
            }
        }
    }

    if (best_pen < 0) {
        const Node u = route1[best_i];
        const Node v = route2[best_j];

        const Node ins_v = (best_slot_v == kReplaceSlot)
            ? best_i
            : (best_slot_v < best_i ? best_slot_v : best_slot_v - 1);
        route1.erase(route1.begin() + static_cast<std::ptrdiff_t>(best_i));
        route1.insert(route1.begin() + static_cast<std::ptrdiff_t>(ins_v), v);

        const Node ins_u = (best_slot_u == kReplaceSlot)
            ? best_j
            : (best_slot_u < best_j ? best_slot_u : best_slot_u - 1);
        route2.erase(route2.begin() + static_cast<std::ptrdiff_t>(best_j));
        route2.insert(route2.begin() + static_cast<std::ptrdiff_t>(ins_u), u);

        ++move_clock_;
        rebuild_route(r1);
        rebuild_route(r2);
        sol_.cost += best_delta_dist;
        excess_load_ += best_delta_exc;
        return true;
    }
    return false;
}

LocalSearch::MoveResult LocalSearch::eval_and_apply_substep(Node a, Node b, int sub_step) {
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
        default: return {};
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
    default: return {};
    }
}

bool LocalSearch::advance() {
    if (done_) {
        return false;
    }

    if (in_swap_star_) {
        const Node r2 = ss_candidates_[ss_cand_idx_];
        if (try_swap_star_pair(ss_r1_, r2)) {
            in_swap_star_ = false;
            stale_customers_ = 0;
            neighbor_idx_ = 0;
            sub_step_ = 0;
        } else {
            ++ss_cand_idx_;
        }
        seek();
        return true;
    }

    const Node a = customer_;
    const Node b = neighbors_[customer_][neighbor_idx_];
    const bool same_route = (location_[a].route == location_[b].route);
    ++evaluated_;

    const MoveResult res = eval_and_apply_substep(a, b, sub_step_);
    if (res.accepted) {
        sol_.cost += res.delta_dist;
        excess_load_ += res.delta_excess;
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
    Cost best_feas_cost = (excess_load_ == 0) ? sol_.cost : std::numeric_limits<Cost>::max();
    while (!done_ && (!has_cap || evaluated_ < eval_cap) && !(stop && stop())) {
        if (!advance()) {
            break;
        }
        if (excess_load_ == 0 && sol_.cost < best_feas_cost) {
            best_feas_cost = sol_.cost;
            if (on_improve) {
                on_improve(sol_);
            }
        }
    }
}

} // namespace cvrp
