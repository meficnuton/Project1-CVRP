#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace cvrp {
namespace {

constexpr double kMutationProb = 0.2;
// Separate RNG seed mix so LS activation draws never perturb the GA operator stream.
constexpr std::uint64_t kLsRngSalt = 0x9e3779b97f4a7c15ULL;

struct Individual {
    Route tour;
    Solution sol;
    std::vector<Node> pred;
    std::vector<Node> succ;
    double biased_fitness{0.0};
};

void fill_adjacency(const Solution& sol, Node num_customers,
                    std::vector<Node>& pred, std::vector<Node>& succ) {
    pred.assign(num_customers + 1, 0);
    succ.assign(num_customers + 1, 0);
    for (const auto& route : sol.routes) {
        for (std::size_t p = 0; p < route.size(); ++p) {
            const Node v = route[p];
            pred[v] = (p > 0) ? route[p - 1] : Node{0};
            succ[v] = (p + 1 < route.size()) ? route[p + 1] : Node{0};
        }
    }
}

double adj_broken_pairs_distance(const Individual& a, const Individual& b, Node num_customers) {
    if (num_customers == 0) {
        return 0.0;
    }
    std::size_t broken = 0;
    for (Node v = 1; v <= num_customers; ++v) {
        const Node pa = a.pred[v];
        const Node sa = a.succ[v];
        const Node pb = b.pred[v];
        const Node sb = b.succ[v];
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

} // namespace

SearchResult run_ma(const Instance& inst, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop) {
    if (cfg.population < 2 || cfg.steps == 0 || cfg.neighbors == 0) {
        throw std::invalid_argument("MA requires population >= 2 and positive steps, neighbors");
    }
    if (!std::isfinite(cfg.ls_prob) || cfg.ls_prob < 0.0 || cfg.ls_prob > 1.0) {
        throw std::invalid_argument("MA requires ls_prob in [0, 1]");
    }

    const Node num_customers = inst.nodes.size() - 1;
    const bool use_biased = (cfg.diversity == DiversityMode::Biased);
    const bool use_dedup = (cfg.diversity == DiversityMode::Dedup);
    const bool legacy_mode =
        (!use_biased && !use_dedup && !cfg.init_ls && cfg.restart_patience == 0);

    std::mt19937_64 rng(cfg.seed);
    std::mt19937_64 ls_rng(cfg.seed ^ kLsRngSalt);
    std::bernoulli_distribution should_ls(cfg.ls_prob);
    const auto is_over = [&] { return stop && stop(); };

    Route identity(num_customers);
    std::iota(identity.begin(), identity.end(), Node{1});
    const auto random_tour = [&] {
        Route perm = identity;
        std::shuffle(perm.begin(), perm.end(), rng);
        return perm;
    };

    SearchResult result;
    result.best.cost = std::numeric_limits<Cost>::max();
    std::uint64_t step = 0;
    std::uint64_t stagnant_steps = 0;

    const auto observe = [&](const Solution& sol) {
        if (sol.cost < result.best.cost && !is_over()) {
            if (emit) {
                emit(step, sol);
            }
            result.best = sol;
            stagnant_steps = 0;
        }
    };

    const Neighbors neighbors =
        (cfg.ls_prob > 0.0 && !is_over()) ? nearest(inst, cfg.neighbors) : Neighbors{};
    if (is_over()) {
        return result;
    }

    const auto improve = [&](Solution sol) {
        LocalSearch ls(inst, neighbors, std::move(sol), cfg.ls_mode);
        ls.run(cfg.ls_cap, stop, [&](const Solution& improved) { observe(improved); });
        result.evaluations += ls.evaluated();
        ++result.ls_runs;
        return ls.solution();
    };

    const std::size_t pop_cap = cfg.population + 1;
    std::vector<Individual> pop;
    pop.reserve(pop_cap);
    std::vector<double> dist_mat(use_biased ? pop_cap * pop_cap : 0, 0.0);
    const auto dist_at = [&](std::size_t i, std::size_t j) -> double& {
        return dist_mat[i * pop_cap + j];
    };

    const auto recompute_biased_fitness = [&]() {
        const std::size_t m = pop.size();
        if (m <= 1) {
            if (m == 1) {
                pop[0].biased_fitness = 1.0;
            }
            return;
        }
        const std::size_t n_close = std::min<std::size_t>(3, m - 1);
        std::vector<double> div_score(m, 0.0);
        std::vector<double> row;
        row.reserve(m - 1);
        for (std::size_t i = 0; i < m; ++i) {
            row.clear();
            for (std::size_t j = 0; j < m; ++j) {
                if (j != i) {
                    row.push_back(dist_at(i, j));
                }
            }
            std::partial_sort(row.begin(),
                              row.begin() + static_cast<std::ptrdiff_t>(n_close),
                              row.end());
            double sum = 0.0;
            for (std::size_t k = 0; k < n_close; ++k) {
                sum += row[k];
            }
            div_score[i] = sum / static_cast<double>(n_close);
        }

        std::vector<std::size_t> order_cost(m);
        std::iota(order_cost.begin(), order_cost.end(), 0);
        std::sort(order_cost.begin(), order_cost.end(), [&](std::size_t i, std::size_t j) {
            return std::tie(pop[i].sol.cost, i) < std::tie(pop[j].sol.cost, j);
        });

        std::vector<std::size_t> order_div(m);
        std::iota(order_div.begin(), order_div.end(), 0);
        std::sort(order_div.begin(), order_div.end(), [&](std::size_t i, std::size_t j) {
            if (div_score[i] != div_score[j]) {
                return div_score[i] > div_score[j];
            }
            return std::tie(pop[i].sol.cost, i) < std::tie(pop[j].sol.cost, j);
        });

        std::vector<std::size_t> rank_cost(m, 0);
        std::vector<std::size_t> rank_div(m, 0);
        for (std::size_t r = 0; r < m; ++r) {
            rank_cost[order_cost[r]] = r + 1;
            rank_div[order_div[r]] = r + 1;
        }

        const std::size_t n_elite = std::min(m, std::max<std::size_t>(2, cfg.population / 6));
        const double div_weight = 1.0 - static_cast<double>(n_elite) / static_cast<double>(m);
        for (std::size_t i = 0; i < m; ++i) {
            pop[i].biased_fitness =
                static_cast<double>(rank_cost[i]) + div_weight * static_cast<double>(rank_div[i]);
        }
    };

    const auto rebuild_distance_matrix = [&]() {
        const std::size_t m = pop.size();
        for (std::size_t i = 0; i < m; ++i) {
            dist_at(i, i) = 0.0;
            for (std::size_t j = i + 1; j < m; ++j) {
                const double d = adj_broken_pairs_distance(pop[i], pop[j], num_customers);
                dist_at(i, j) = d;
                dist_at(j, i) = d;
            }
        }
        recompute_biased_fitness();
    };

    const auto make_individual = [&](Route tour, Solution sol) {
        Individual ind;
        ind.tour = std::move(tour);
        ind.sol = std::move(sol);
        if (use_biased) {
            fill_adjacency(ind.sol, num_customers, ind.pred, ind.succ);
        }
        return ind;
    };

    const auto add_initial_individual = [&](Individual ind) {
        const std::size_t idx = pop.size();
        if (use_biased) {
            dist_at(idx, idx) = 0.0;
            for (std::size_t i = 0; i < idx; ++i) {
                const double d = adj_broken_pairs_distance(ind, pop[i], num_customers);
                dist_at(idx, i) = d;
                dist_at(i, idx) = d;
            }
        }
        pop.push_back(std::move(ind));
    };

    // Seed initial population.
    Solution initial = savings(inst);
    observe(initial);
    if (cfg.init_ls && cfg.ls_prob > 0.0 && !is_over()) {
        initial = improve(std::move(initial));
    }
    Route initial_tour = flatten_routes(initial);
    add_initial_individual(make_individual(std::move(initial_tour), std::move(initial)));

    while (pop.size() < cfg.population && !is_over()) {
        const std::size_t max_attempts = (use_biased && cfg.init_ls) ? 4 : 1;
        Individual chosen;
        for (std::size_t attempt = 0; attempt < max_attempts && !is_over(); ++attempt) {
            Route tour = random_tour();
            Solution sol = split(inst, tour);
            observe(sol);
            if (cfg.init_ls && cfg.ls_prob > 0.0 && !is_over()) {
                sol = improve(std::move(sol));
                tour = flatten_routes(sol);
            }
            chosen = make_individual(std::move(tour), std::move(sol));
            if (!use_biased || attempt + 1 >= max_attempts) {
                break;
            }
            bool is_clone = false;
            for (const auto& existing : pop) {
                if (adj_broken_pairs_distance(chosen, existing, num_customers) == 0.0) {
                    is_clone = true;
                    break;
                }
            }
            if (!is_clone) {
                break;
            }
        }
        if (chosen.sol.routes.empty()) {
            break;
        }
        add_initial_individual(std::move(chosen));
    }

    if (pop.size() < 2) {
        return result;
    }
    if (use_biased) {
        recompute_biased_fitness();
    }

    const auto legacy_tournament_select = [&]() -> const Route& {
        std::uniform_int_distribution<Node> pick(0, pop.size() - 1);
        const Node a = pick(rng);
        const Node b = pick(rng);
        return pop[pop[a].sol.cost <= pop[b].sol.cost ? a : b].tour;
    };

    const auto better_parent = [&](std::size_t i, std::size_t j) -> std::size_t {
        if (use_biased) {
            if (pop[i].biased_fitness != pop[j].biased_fitness) {
                return pop[i].biased_fitness < pop[j].biased_fitness ? i : j;
            }
        }
        return pop[i].sol.cost <= pop[j].sol.cost ? i : j;
    };

    const auto select_distinct_parents = [&]() -> std::pair<std::size_t, std::size_t> {
        const std::size_t m = pop.size();
        const std::size_t a1 = std::uniform_int_distribution<std::size_t>(0, m - 1)(rng);
        std::size_t a2 = std::uniform_int_distribution<std::size_t>(0, m - 2)(rng);
        if (a2 >= a1) {
            ++a2;
        }
        const std::size_t parent_a = better_parent(a1, a2);
        if (m == 2) {
            return {parent_a, 1 - parent_a};
        }

        std::size_t b1 = std::uniform_int_distribution<std::size_t>(0, m - 2)(rng);
        if (b1 >= parent_a) {
            ++b1;
        }
        std::size_t b2 = std::uniform_int_distribution<std::size_t>(0, m - 3)(rng);
        const std::size_t lo = std::min(parent_a, b1);
        const std::size_t hi = std::max(parent_a, b1);
        if (b2 >= lo) {
            ++b2;
        }
        if (b2 >= hi) {
            ++b2;
        }
        const std::size_t parent_b = better_parent(b1, b2);
        return {parent_a, parent_b};
    };

    std::bernoulli_distribution should_mutate(kMutationProb);

    for (std::uint64_t t = 0; t < cfg.steps && !is_over(); ++t) {
        step = t + 1;
        result.steps = step;
        const Cost best_before_step = result.best.cost;

        Route child_tour;
        if (legacy_mode) {
            const Route& parent_a = legacy_tournament_select();
            const Route& parent_b = legacy_tournament_select();
            child_tour = crossover_tours(parent_a, parent_b, cfg.crossover, rng);
        } else {
            const auto [pa, pb] = select_distinct_parents();
            child_tour = crossover_tours(pop[pa].tour, pop[pb].tour, cfg.crossover, rng);
        }

        if (should_mutate(rng)) {
            mutate(child_tour, rng, cfg.mutation);
        }

        Solution child_sol = split(inst, child_tour);
        observe(child_sol);

        if (!is_over() && should_ls(ls_rng)) {
            child_sol = improve(std::move(child_sol));
            // Keep improved routes directly as giant tour without re-running Split.
            child_tour = flatten_routes(child_sol);
        }

        if (!use_biased) {
            auto worst = pop.begin();
            for (auto it = pop.begin(); it != pop.end(); ++it) {
                if (it->sol.cost >= worst->sol.cost) {
                    worst = it;
                }
            }
            // Steady-state replacement: preserve insertion age order; discard child on ties.
            if (child_sol.cost < worst->sol.cost) {
                bool duplicate = false;
                if (use_dedup) {
                    for (const auto& ind : pop) {
                        if (ind.sol.cost == child_sol.cost &&
                            broken_pairs_distance(child_sol, ind.sol, num_customers) == 0.0) {
                            duplicate = true;
                            break;
                        }
                    }
                }
                if (!duplicate) {
                    pop.erase(worst);
                    pop.push_back(make_individual(std::move(child_tour), std::move(child_sol)));
                }
            }
        } else {
            Individual child = make_individual(std::move(child_tour), std::move(child_sol));
            const std::size_t m = pop.size();
            std::vector<double> d_new(m, 0.0);
            bool is_clone = false;
            for (std::size_t i = 0; i < m; ++i) {
                d_new[i] = adj_broken_pairs_distance(child, pop[i], num_customers);
                if (d_new[i] == 0.0) {
                    is_clone = true;
                    break;
                }
            }
            if (!is_clone) {
                const std::size_t new_idx = pop.size();
                pop.push_back(std::move(child));
                dist_at(new_idx, new_idx) = 0.0;
                for (std::size_t i = 0; i < new_idx; ++i) {
                    dist_at(new_idx, i) = d_new[i];
                    dist_at(i, new_idx) = d_new[i];
                }
                recompute_biased_fitness();

                Cost min_cost = pop[0].sol.cost;
                std::size_t min_idx = 0;
                for (std::size_t i = 1; i < pop.size(); ++i) {
                    if (pop[i].sol.cost < min_cost) {
                        min_cost = pop[i].sol.cost;
                        min_idx = i;
                    }
                }

                std::size_t worst_idx = pop.size();
                for (std::size_t i = 0; i < pop.size(); ++i) {
                    if (pop[i].sol.cost == min_cost) {
                        continue;
                    }
                    if (worst_idx == pop.size() ||
                        pop[i].biased_fitness > pop[worst_idx].biased_fitness ||
                        (pop[i].biased_fitness == pop[worst_idx].biased_fitness &&
                         pop[i].sol.cost > pop[worst_idx].sol.cost)) {
                        worst_idx = i;
                    }
                }
                if (worst_idx == pop.size()) {
                    // Fallback if every member ties at min_cost: protect min_idx.
                    for (std::size_t i = 0; i < pop.size(); ++i) {
                        if (i == min_idx) {
                            continue;
                        }
                        if (worst_idx == pop.size() ||
                            pop[i].biased_fitness > pop[worst_idx].biased_fitness) {
                            worst_idx = i;
                        }
                    }
                }

                const std::size_t last = pop.size() - 1;
                if (worst_idx != last) {
                    pop[worst_idx] = std::move(pop[last]);
                    for (std::size_t i = 0; i < last; ++i) {
                        if (i != worst_idx) {
                            dist_at(worst_idx, i) = dist_at(last, i);
                            dist_at(i, worst_idx) = dist_at(i, last);
                        }
                    }
                    dist_at(worst_idx, worst_idx) = 0.0;
                }
                pop.pop_back();
                recompute_biased_fitness();
            }
        }

        if (result.best.cost < best_before_step) {
            stagnant_steps = 0;
        } else {
            ++stagnant_steps;
        }

        if (cfg.restart_patience > 0 && stagnant_steps >= cfg.restart_patience && !is_over()) {
            std::sort(pop.begin(), pop.end(), [](const Individual& a, const Individual& b) {
                return a.sol.cost < b.sol.cost;
            });
            const std::size_t n_keep =
                std::max<std::size_t>(2, std::min(pop.size(), cfg.population / 4));
            pop.resize(n_keep);

            while (pop.size() < cfg.population && !is_over()) {
                Route tour = random_tour();
                Solution sol = split(inst, tour);
                observe(sol);
                if (cfg.ls_prob > 0.0 && !is_over() && (cfg.init_ls || should_ls(ls_rng))) {
                    sol = improve(std::move(sol));
                    tour = flatten_routes(sol);
                }
                Individual restarted = make_individual(std::move(tour), std::move(sol));
                if (use_biased) {
                    bool is_clone = false;
                    for (const auto& existing : pop) {
                        if (adj_broken_pairs_distance(restarted, existing, num_customers) == 0.0) {
                            is_clone = true;
                            break;
                        }
                    }
                    if (is_clone && pop.size() >= n_keep) {
                        // Still push if needed to avoid infinite loops on tiny instances,
                        // unless we want one retry? Actually let's do 1 quick retry max.
                        Route retry_tour = random_tour();
                        Solution retry_sol = split(inst, retry_tour);
                        observe(retry_sol);
                        if (cfg.ls_prob > 0.0 && !is_over() && (cfg.init_ls || should_ls(ls_rng))) {
                            retry_sol = improve(std::move(retry_sol));
                            retry_tour = flatten_routes(retry_sol);
                        }
                        restarted = make_individual(std::move(retry_tour), std::move(retry_sol));
                    }
                }
                pop.push_back(std::move(restarted));
            }
            if (use_biased) {
                rebuild_distance_matrix();
            }
            stagnant_steps = 0;
        }
    }

    return result;
}

} // namespace cvrp
