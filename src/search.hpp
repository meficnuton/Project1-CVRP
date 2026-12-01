#pragma once

#include "cvrp.hpp"

#include <functional>
#include <random>
#include <string>
#include <vector>

namespace cvrp {

using Neighbors = std::vector<Route>;
using Observe = std::function<void(std::uint64_t, const Solution&)>;
using Stop = std::function<bool()>;

Neighbors nearest(const Instance& inst, std::size_t k);

// Resumable first-improvement local search (Relocate -> Swap -> 2-opt).
// Each advance() call evaluates at most one candidate move.
class LocalSearch {
public:
    LocalSearch(const Instance& inst, const Neighbors& neighbors, Solution initial);

    bool advance();
    bool exhausted() const { return done_; }
    std::uint64_t evaluated() const { return evaluated_; }
    const Solution& solution() const { return sol_; }

private:
    enum class Phase { Relocate = 0, Swap = 1, TwoOpt = 2, Done = 3 };
    struct Location {
        Node route;
        Node pos;
    };

    const Instance& inst_;
    const Neighbors& neighbors_;
    Solution sol_;
    std::vector<Cost> loads_;
    std::vector<Location> location_;

    Node customer_{1};
    Node neighbor_idx_{0};
    Phase phase_{Phase::Relocate};
    bool insert_after_{false};
    std::uint64_t evaluated_{0};
    bool done_{false};

    void refresh();
    void seek();
    Cost try_relocate(Node a, Node b);
    Cost try_swap(Node a, Node b);
    Cost try_two_opt(Node a, Node b);
};

enum class Crossover { OX, PMX, CX };
enum class Mutation { Swap, Inversion, Insertion };

Route ox(const Route& parent_a, const Route& parent_b, Node left, Node right);
Route pmx(const Route& parent_a, const Route& parent_b, Node left, Node right);
Route cx(const Route& parent_a, const Route& parent_b);
Route crossover_tours(const Route& parent_a, const Route& parent_b,
                      Crossover kind, std::mt19937_64& rng);

void mutate(Route& tour, std::mt19937_64& rng, Mutation kind = Mutation::Swap);
Route flatten_routes(const Solution& sol);

struct SearchConfig {
    std::uint64_t seed{1};
    std::uint64_t steps{100};
    std::uint64_t ls_cap{1000}; // 0 = run local search until local optimum
    double ls_prob{1.0};        // probability of applying local search to each MA offspring
    std::size_t population{24};
    std::size_t neighbors{20};
    Crossover crossover{Crossover::OX};
    Mutation mutation{Mutation::Swap};
};

struct SearchResult {
    Solution best;
    std::uint64_t evaluations{};
    std::uint64_t ls_runs{};
    std::uint64_t steps{};
};

SearchResult run_ga(const Instance& inst, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop = {});
SearchResult run_multistart(const Instance& inst, const SearchConfig& cfg,
                            const Observe& emit, const Stop& stop = {});
SearchResult run_ma(const Instance& inst, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop = {});

SearchResult search(const Instance& inst, const std::string& method, const SearchConfig& cfg,
                    const Observe& emit, const Stop& stop = {});

double process_cpu_seconds();

} // namespace cvrp
