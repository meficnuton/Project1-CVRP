#include "search.hpp"

#include <algorithm>
#include <stdexcept>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <ctime>
#endif

namespace cvrp {

double process_cpu_seconds() {
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
        throw std::runtime_error("GetProcessTimes failed");
    }
    const auto to_ticks = [](FILETIME ft) {
        return (std::uint64_t{ft.dwHighDateTime} << 32) | ft.dwLowDateTime;
    };
    return static_cast<double>(to_ticks(kernel) + to_ticks(user)) * 1e-7;
#else
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) {
        throw std::runtime_error("CPU clock failed");
    }
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
#endif
}

// Order Crossover (OX): copy parent_a[left..right], then fill remaining positions
// circularly from parent_b starting at (right + 1) % n. Time: O(n).
Route ox(const Route& parent_a, const Route& parent_b, Node left, Node right) {
    const Node n = parent_a.size();
    Route child(n);
    std::vector<bool> used(n + 1, false);

    for (Node i = left; i <= right; ++i) {
        child[i] = parent_a[i];
        used[parent_a[i]] = true;
    }

    Node write_pos = (right + 1) % n;
    for (Node step = 0; step < n; ++step) {
        const Node gene = parent_b[(right + 1 + step) % n];
        if (!used[gene]) {
            child[write_pos] = gene;
            write_pos = (write_pos + 1) % n;
        }
    }
    return child;
}

// Partially Mapped Crossover (PMX): copy parent_a[left..right], resolve mapped conflicts
// from parent_b[left..right], and fill remaining slots from parent_b. Time: O(n).
Route pmx(const Route& parent_a, const Route& parent_b, Node left, Node right) {
    const Node n = parent_a.size();
    Route child(n, 0);
    std::vector<bool> in_segment(n + 1, false);
    std::vector<Node> pos_in_b(n + 1, 0);

    for (Node i = 0; i < n; ++i) {
        pos_in_b[parent_b[i]] = i;
    }
    for (Node i = left; i <= right; ++i) {
        child[i] = parent_a[i];
        in_segment[parent_a[i]] = true;
    }

    for (Node i = left; i <= right; ++i) {
        const Node val = parent_b[i];
        if (in_segment[val]) {
            continue;
        }
        Node pos = i;
        while (pos >= left && pos <= right) {
            pos = pos_in_b[parent_a[pos]];
        }
        child[pos] = val;
    }

    for (Node i = 0; i < n; ++i) {
        if (child[i] == 0) {
            child[i] = parent_b[i];
        }
    }
    return child;
}

// Cycle Crossover (CX): partition indices into permutation cycles and alternate
// copying each cycle from parent_a and parent_b. Time: O(n).
Route cx(const Route& parent_a, const Route& parent_b) {
    const Node n = parent_a.size();
    Route child(n, 0);
    std::vector<Node> pos_in_a(n + 1, 0);
    std::vector<bool> visited(n, false);

    for (Node i = 0; i < n; ++i) {
        pos_in_a[parent_a[i]] = i;
    }

    bool take_from_a = true;
    for (Node start = 0; start < n; ++start) {
        if (visited[start]) {
            continue;
        }
        Node idx = start;
        while (!visited[idx]) {
            visited[idx] = true;
            child[idx] = take_from_a ? parent_a[idx] : parent_b[idx];
            idx = pos_in_a[parent_b[idx]];
        }
        take_from_a = !take_from_a;
    }
    return child;
}

Route crossover_tours(const Route& parent_a, const Route& parent_b,
                      Crossover kind, std::mt19937_64& rng) {
    if (kind == Crossover::CX) {
        return cx(parent_a, parent_b);
    }
    std::uniform_int_distribution<Node> cut_dist(0, parent_a.size() - 1);
    const Node cut1 = cut_dist(rng);
    const Node cut2 = cut_dist(rng);
    const Node left = std::min(cut1, cut2);
    const Node right = std::max(cut1, cut2);
    if (kind == Crossover::PMX) {
        return pmx(parent_a, parent_b, left, right);
    }
    return ox(parent_a, parent_b, left, right);
}

void mutate(Route& tour, std::mt19937_64& rng, Mutation kind) {
    if (tour.size() < 2) {
        return;
    }
    const Node a = std::uniform_int_distribution<Node>(0, tour.size() - 1)(rng);
    Node b = std::uniform_int_distribution<Node>(0, tour.size() - 2)(rng);
    if (b >= a) {
        ++b;
    }

    if (kind == Mutation::Swap) {
        std::swap(tour[a], tour[b]);
    } else if (kind == Mutation::Inversion) {
        const Node lo = std::min(a, b);
        const Node hi = std::max(a, b);
        std::reverse(tour.begin() + static_cast<std::ptrdiff_t>(lo),
                     tour.begin() + static_cast<std::ptrdiff_t>(hi + 1));
    } else {
        // Insertion: move tour[a] to index b.
        if (a < b) {
            std::rotate(tour.begin() + static_cast<std::ptrdiff_t>(a),
                        tour.begin() + static_cast<std::ptrdiff_t>(a + 1),
                        tour.begin() + static_cast<std::ptrdiff_t>(b + 1));
        } else {
            std::rotate(tour.begin() + static_cast<std::ptrdiff_t>(b),
                        tour.begin() + static_cast<std::ptrdiff_t>(a),
                        tour.begin() + static_cast<std::ptrdiff_t>(a + 1));
        }
    }
}

Route flatten_routes(const Solution& sol) {
    Route tour;
    for (const auto& route : sol.routes) {
        tour.insert(tour.end(), route.begin(), route.end());
    }
    return tour;
}

double broken_pairs_distance(const Solution& a, const Solution& b, Node num_customers) {
    if (num_customers == 0) {
        return 0.0;
    }
    std::vector<Node> pred_a(num_customers + 1, 0);
    std::vector<Node> succ_a(num_customers + 1, 0);
    std::vector<Node> pred_b(num_customers + 1, 0);
    std::vector<Node> succ_b(num_customers + 1, 0);

    const auto fill_adj = [](const Solution& sol, std::vector<Node>& pred,
                             std::vector<Node>& succ) {
        for (const auto& route : sol.routes) {
            for (std::size_t p = 0; p < route.size(); ++p) {
                const Node v = route[p];
                pred[v] = (p > 0) ? route[p - 1] : Node{0};
                succ[v] = (p + 1 < route.size()) ? route[p + 1] : Node{0};
            }
        }
    };
    fill_adj(a, pred_a, succ_a);
    fill_adj(b, pred_b, succ_b);

    std::size_t broken = 0;
    for (Node v = 1; v <= num_customers; ++v) {
        const Node pa = pred_a[v];
        const Node sa = succ_a[v];
        const Node pb = pred_b[v];
        const Node sb = succ_b[v];
        int matches = 0;
        if ((pa == pb && sa == sb) || (pa == sb && sa == pb)) {
            matches = 2;
        } else if (pa == pb || pa == sb || sa == pb || sa == sb) {
            matches = 1;
        }
        broken += static_cast<std::size_t>(2 - matches);
    }
    return static_cast<double>(broken) / static_cast<double>(2 * num_customers);
}

SearchResult search(const Instance& inst, const std::string& method, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop) {
    if (cfg.population < 2 || cfg.steps == 0 || cfg.neighbors == 0) {
        throw std::invalid_argument("search options must be positive and population >= 2");
    }
    if (method == "ga") {
        return run_ga(inst, cfg, emit, stop);
    }
    if (method == "multistart") {
        return run_multistart(inst, cfg, emit, stop);
    }
    if (method == "ma") {
        return run_ma(inst, cfg, emit, stop);
    }
    throw std::invalid_argument("unknown search method");
}

} // namespace cvrp
