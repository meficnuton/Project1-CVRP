#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cvrp {
namespace {

constexpr double kMutationProb = 0.2;
// Separate RNG seed mix so LS activation draws never perturb the GA operator stream.
constexpr std::uint64_t kLsRngSalt = 0x9e3779b97f4a7c15ULL;

struct Individual {
    Route tour;
    Solution sol;
};

} // namespace

SearchResult run_ma(const Instance& inst, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop) {
    if (cfg.population < 2 || cfg.steps == 0 || cfg.neighbors == 0) {
        throw std::invalid_argument("MA requires population >= 2 and positive steps, neighbors");
    }
    if (!std::isfinite(cfg.ls_prob) || cfg.ls_prob < 0.0 || cfg.ls_prob > 1.0) {
        throw std::invalid_argument("MA requires ls_prob in [0, 1]");
    }

    std::mt19937_64 rng(cfg.seed);
    std::mt19937_64 ls_rng(cfg.seed ^ kLsRngSalt);
    std::bernoulli_distribution should_ls(cfg.ls_prob);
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

    const Neighbors neighbors =
        (cfg.ls_prob > 0.0 && !is_over()) ? nearest(inst, cfg.neighbors) : Neighbors{};
    if (is_over()) {
        return result;
    }

    const auto improve = [&](Solution sol) {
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
        return ls.solution();
    };

    // Seed population identically to GA (no local search on initial individuals).
    std::vector<Individual> pop;
    pop.reserve(cfg.population);

    Solution initial = savings(inst);
    observe(initial);
    pop.push_back({flatten_routes(initial), std::move(initial)});

    while (pop.size() < cfg.population && !is_over()) {
        Route tour = random_tour();
        Solution sol = split(inst, tour);
        observe(sol);
        pop.push_back({std::move(tour), std::move(sol)});
    }

    const auto tournament_select = [&]() -> const Route& {
        std::uniform_int_distribution<Node> pick(0, pop.size() - 1);
        const Node a = pick(rng);
        const Node b = pick(rng);
        return pop[pop[a].sol.cost <= pop[b].sol.cost ? a : b].tour;
    };

    std::uniform_int_distribution<Node> cut_dist(0, identity.size() - 1);
    std::bernoulli_distribution should_mutate(kMutationProb);

    for (std::uint64_t t = 0; t < cfg.steps && !is_over(); ++t) {
        step = t + 1;
        result.steps = step;

        const Route& parent_a = tournament_select();
        const Route& parent_b = tournament_select();
        const Node cut1 = cut_dist(rng);
        const Node cut2 = cut_dist(rng);

        Route child_tour = ox(parent_a, parent_b, std::min(cut1, cut2), std::max(cut1, cut2));
        if (should_mutate(rng)) {
            mutate(child_tour, rng);
        }

        Solution child_sol = split(inst, child_tour);
        observe(child_sol);

        if (!is_over() && should_ls(ls_rng)) {
            child_sol = improve(std::move(child_sol));
            // Keep improved routes directly as giant tour without re-running Split.
            child_tour = flatten_routes(child_sol);
        }

        auto worst = pop.begin();
        for (auto it = pop.begin(); it != pop.end(); ++it) {
            if (it->sol.cost >= worst->sol.cost) {
                worst = it;
            }
        }

        // Steady-state replacement: preserve insertion age order; discard child on ties.
        if (child_sol.cost < worst->sol.cost) {
            pop.erase(worst);
            pop.push_back({std::move(child_tour), std::move(child_sol)});
        }
    }

    return result;
}

} // namespace cvrp
