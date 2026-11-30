#include "cvrp.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cvrp {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error(msg);
}

Cost add_checked(Cost a, Cost b, const char* ctx) {
    constexpr Cost lo = std::numeric_limits<Cost>::min();
    constexpr Cost hi = std::numeric_limits<Cost>::max();
    if ((b > 0 && a > hi - b) || (b < 0 && a < lo - b)) {
        fail(std::string(ctx) + ": signed 64-bit arithmetic overflow");
    }
    return a + b;
}

Cost sub_checked(Cost a, Cost b, const char* ctx) {
    constexpr Cost lo = std::numeric_limits<Cost>::min();
    constexpr Cost hi = std::numeric_limits<Cost>::max();
    if ((b > 0 && a < lo + b) || (b < 0 && a > hi + b)) {
        fail(std::string(ctx) + ": signed 64-bit arithmetic overflow");
    }
    return a - b;
}

void require_distances(const Instance& inst, const char* ctx) {
    const std::size_t n = inst.nodes.size();
    if (inst.distances.size() != n * n) {
        fail(std::string(ctx) +
             ": distance matrix not prepared (call Instance::prepare_distances first)");
    }
}

Cost route_cost(const Instance& inst, const Route& route, const char* ctx) {
    Cost total = inst.dist(0, route.front());
    for (std::size_t k = 0; k + 1 < route.size(); ++k) {
        total = add_checked(total, inst.dist(route[k], route[k + 1]), ctx);
    }
    return add_checked(total, inst.dist(route.back(), 0), ctx);
}

} // namespace

// Optimal giant-tour partitioning via shortest-path DP on the feasible route DAG.
// Time: O(n^2) worst case (breaks early on capacity Q); extra space: O(n).
Solution split(const Instance& inst, const Route& tour) {
    if (inst.nodes.empty()) {
        fail("split: instance has no depot node");
    }
    const std::size_t num_customers = inst.nodes.size() - 1;
    if (tour.size() != num_customers) {
        fail("split: tour is not a permutation of the customer set (wrong length)");
    }

    std::vector<char> seen(num_customers + 1, 0);
    for (Node v : tour) {
        if (v == 0 || v > num_customers || seen[v]) {
            fail("split: tour is not a permutation of the customer set (bad or repeated customer)");
        }
        seen[v] = 1;
    }

    Solution sol;
    if (num_customers == 0) {
        return sol;
    }

    require_distances(inst, "split");
    if (inst.capacity <= 0) {
        fail("split: instance capacity must be positive");
    }
    const Cost capacity = inst.capacity;

    // prefix_demand[j] = sum of demands for tour[0..j-1]
    // prefix_travel[j] = internal travel cost along tour[0..j-1]
    std::vector<Cost> prefix_demand(num_customers + 1, 0);
    std::vector<Cost> prefix_travel(num_customers + 1, 0);
    for (std::size_t j = 1; j <= num_customers; ++j) {
        prefix_demand[j] = add_checked(
            prefix_demand[j - 1], inst.nodes[tour[j - 1]].demand, "split demand prefix");
    }
    for (std::size_t j = 2; j <= num_customers; ++j) {
        prefix_travel[j] = add_checked(
            prefix_travel[j - 1], inst.dist(tour[j - 2], tour[j - 1]), "split internal travel prefix");
    }

    constexpr Cost kInf = std::numeric_limits<Cost>::max();
    std::vector<Cost> dp(num_customers + 1, kInf);
    std::vector<Node> pred(num_customers + 1, 0);
    dp[0] = 0;

    for (std::size_t i = 0; i < num_customers; ++i) {
        if (dp[i] == kInf) {
            continue;
        }
        for (std::size_t j = i + 1; j <= num_customers; ++j) {
            if (sub_checked(prefix_demand[j], prefix_demand[i], "split demand window") > capacity) {
                break;
            }
            Cost cost = dp[i];
            cost = add_checked(cost, inst.dist(0, tour[i]), "split arc cost");
            cost = add_checked(
                cost, sub_checked(prefix_travel[j], prefix_travel[i + 1], "split arc cost"),
                "split arc cost");
            cost = add_checked(cost, inst.dist(tour[j - 1], 0), "split arc cost");

            // Strict '<' keeps the earliest predecessor on ties.
            if (cost < dp[j]) {
                dp[j] = cost;
                pred[j] = static_cast<Node>(i);
            }
        }
    }

    if (dp[num_customers] == kInf) {
        fail("split: no feasible partition of the tour under capacity Q");
    }
    sol.cost = dp[num_customers];

    for (std::size_t j = num_customers; j > 0;) {
        const std::size_t i = pred[j];
        sol.routes.emplace_back(
            tour.begin() + static_cast<std::ptrdiff_t>(i),
            tour.begin() + static_cast<std::ptrdiff_t>(j));
        j = i;
    }
    std::reverse(sol.routes.begin(), sol.routes.end());
    return sol;
}

// Parallel Clarke-Wright Savings with tie-breaking by customer index.
// Time: O(n^2 log n); space: O(n^2).
Solution savings(const Instance& inst) {
    if (inst.nodes.empty()) {
        fail("savings: instance has no depot node");
    }
    if (inst.capacity <= 0) {
        fail("savings: instance capacity must be positive");
    }
    const std::size_t num_customers = inst.nodes.size() - 1;
    Solution sol;
    if (num_customers == 0) {
        return sol;
    }

    require_distances(inst, "savings");
    const auto& nodes = inst.nodes;
    const Cost capacity = inst.capacity;

    std::vector<Route> routes(num_customers);
    std::vector<std::size_t> route_of(num_customers + 1, 0);
    std::vector<Cost> loads(num_customers, 0);
    for (std::size_t k = 0; k < num_customers; ++k) {
        const Node customer = static_cast<Node>(k + 1);
        routes[k] = Route{customer};
        route_of[customer] = k;
        loads[k] = nodes[customer].demand;
    }

    struct Saving {
        Cost value;
        Node a;
        Node b;
    };
    std::vector<Saving> candidates;
    candidates.reserve((num_customers * (num_customers - 1)) / 2);
    for (Node a = 1; a <= num_customers; ++a) {
        const Cost dist_a = inst.dist(0, a);
        for (Node b = a + 1; b <= num_customers; ++b) {
            Cost value = add_checked(dist_a, inst.dist(0, b), "savings value");
            value = sub_checked(value, inst.dist(a, b), "savings value");
            if (value > 0) {
                candidates.push_back({value, a, b});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const Saving& lhs, const Saving& rhs) {
        if (lhs.value != rhs.value) {
            return lhs.value > rhs.value;
        }
        if (lhs.a != rhs.a) {
            return lhs.a < rhs.a;
        }
        return lhs.b < rhs.b;
    });

    for (const Saving& cand : candidates) {
        const std::size_t ra = route_of[cand.a];
        const std::size_t rb = route_of[cand.b];
        if (ra == rb) {
            continue;
        }

        const Route& route_a = routes[ra];
        const Route& route_b = routes[rb];
        const bool a_front = route_a.front() == cand.a;
        const bool a_back = route_a.back() == cand.a;
        const bool b_front = route_b.front() == cand.b;
        const bool b_back = route_b.back() == cand.b;
        if ((!a_front && !a_back) || (!b_front && !b_back)) {
            continue;
        }

        const Cost merged_load = add_checked(loads[ra], loads[rb], "savings merge load");
        if (merged_load > capacity) {
            continue;
        }

        // Orient endpoints to form edge (a, b); symmetric costs allow reversing either route.
        Route merged;
        if (a_back && b_front) {
            merged = route_a;
            merged.insert(merged.end(), route_b.begin(), route_b.end());
        } else if (a_front && b_back) {
            merged = route_b;
            merged.insert(merged.end(), route_a.begin(), route_a.end());
        } else if (a_front && b_front) {
            merged = Route(route_a.rbegin(), route_a.rend());
            merged.insert(merged.end(), route_b.begin(), route_b.end());
        } else {
            merged = route_a;
            merged.insert(merged.end(), route_b.rbegin(), route_b.rend());
        }

        loads[ra] = merged_load;
        loads[rb] = 0;
        routes[ra] = std::move(merged);
        routes[rb].clear();
        for (Node v : routes[ra]) {
            route_of[v] = ra;
        }
    }

    for (const Route& route : routes) {
        if (!route.empty()) {
            sol.routes.push_back(route);
        }
    }

    // Canonical lexicographical route order.
    std::sort(sol.routes.begin(), sol.routes.end());

    Cost total = 0;
    for (const Route& route : sol.routes) {
        total = add_checked(total, route_cost(inst, route, "savings cost"), "savings cost");
    }
    sol.cost = total;
    return sol;
}

} // namespace cvrp
