#include "search.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cvrp {

SearchResult run_multistart(const Instance& inst, const SearchConfig& cfg,
                            const Observe& emit, const Stop& stop) {
    if (cfg.steps == 0 || cfg.neighbors == 0) {
        throw std::invalid_argument("multi-start LS requires positive steps and neighbors");
    }

    std::mt19937_64 rng(cfg.seed);
    const auto is_over = [&] { return stop && stop(); };

    Route identity(inst.nodes.size() - 1);
    std::iota(identity.begin(), identity.end(), Node{1});
    const auto random_tour = [&] {
        Route perm = identity;
        std::shuffle(perm.begin(), perm.end(), rng);
        return perm;
    };

    SearchResult result;
    result.best.cost = std::numeric_limits<Cost>::max();
    std::uint64_t step = 0;

    const auto observe = [&](const Solution& sol) {
        if (sol.cost < result.best.cost && !is_over()) {
            if (emit) {
                emit(step, sol);
            }
            result.best = sol;
        }
    };

    const Neighbors neighbors = !is_over() ? nearest(inst, cfg.neighbors) : Neighbors{};

    for (std::uint64_t t = 0; t < cfg.steps && !is_over(); ++t) {
        step = t + 1;
        result.steps = step;

        Solution sol = split(inst, random_tour());
        observe(sol);

        if (!is_over()) {
            LocalSearch ls(inst, neighbors, std::move(sol));
            while ((cfg.ls_cap == 0 || ls.evaluated() < cfg.ls_cap) && !is_over()) {
                const Cost prev_cost = ls.solution().cost;
                if (!ls.advance()) {
                    break;
                }
                if (ls.solution().cost < prev_cost) {
                    observe(ls.solution());
                }
            }
            result.evaluations += ls.evaluated();
            ++result.ls_runs;
        }
    }

    return result;
}

} // namespace cvrp
