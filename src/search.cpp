#include "search.hpp"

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
// circularly from parent_b starting at (right + 1) % n.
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

void mutate(Route& tour, std::mt19937_64& rng) {
    if (tour.size() < 2) {
        return;
    }
    const Node a = std::uniform_int_distribution<Node>(0, tour.size() - 1)(rng);
    Node b = std::uniform_int_distribution<Node>(0, tour.size() - 2)(rng);
    if (b >= a) {
        ++b;
    }
    std::swap(tour[a], tour[b]);
}

Route flatten_routes(const Solution& sol) {
    Route tour;
    for (const auto& route : sol.routes) {
        tour.insert(tour.end(), route.begin(), route.end());
    }
    return tour;
}

SearchResult search(const Instance& inst, const std::string& method, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop) {
    if (cfg.population < 2 || cfg.steps == 0 || cfg.ls_cap == 0 || cfg.neighbors == 0) {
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
