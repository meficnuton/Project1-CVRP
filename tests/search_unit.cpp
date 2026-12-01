#include "search.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using namespace cvrp;

void require(bool cond) {
    if (!cond) {
        throw std::runtime_error("search invariant failed");
    }
}

void validate_solution(const Instance& inst, const Solution& sol) {
    std::stringstream buf;
    write_solution(buf, sol);
    validate(buf, inst);
}

Instance make_instance(const std::vector<Customer>& nodes, Cost capacity) {
    Instance inst;
    inst.capacity = capacity;
    inst.nodes = nodes;
    inst.prepare_distances();
    return inst;
}

void test_crossovers_and_mutations(std::mt19937_64& rng) {
    Route a(12);
    std::iota(a.begin(), a.end(), Node{1});
    Route b = a;

    const auto is_valid_perm = [&](const Route& tour) {
        Route sorted = tour;
        std::sort(sorted.begin(), sorted.end());
        return sorted == a;
    };

    for (int trial = 0; trial < 200; ++trial) {
        std::shuffle(b.begin(), b.end(), rng);
        const Node lo = trial % 6;
        const Node hi = 6 + (trial % 6);

        // OX: preserves segment a[lo..hi] and permutation validity.
        Route child_ox = ox(a, b, lo, hi);
        require(std::equal(child_ox.begin() + lo, child_ox.begin() + hi + 1, a.begin() + lo));
        require(is_valid_perm(child_ox));

        // PMX: preserves segment a[lo..hi] and permutation validity.
        Route child_pmx = pmx(a, b, lo, hi);
        require(std::equal(child_pmx.begin() + lo, child_pmx.begin() + hi + 1, a.begin() + lo));
        require(is_valid_perm(child_pmx));

        // CX: every gene comes from the same position in either parent_a or parent_b.
        Route child_cx = cx(a, b);
        require(is_valid_perm(child_cx));
        for (Node i = 0; i < a.size(); ++i) {
            require(child_cx[i] == a[i] || child_cx[i] == b[i]);
        }

        // All three mutations preserve permutation validity and modify the tour.
        for (Mutation kind : {Mutation::Swap, Mutation::Inversion, Mutation::Insertion}) {
            Route mutated = child_ox;
            mutate(mutated, rng, kind);
            require(is_valid_perm(mutated));
            require(mutated != child_ox);
        }
    }
}

void test_relocate_and_capacity() {
    // Relocate empties a singleton route.
    Instance inst = make_instance({{0, 0, 0}, {5, 0, 1}, {6, 0, 1}}, 2);
    Neighbors nn = nearest(inst, 20);
    LocalSearch ls(inst, nn, {{{1}, {2}}, 22});
    require(ls.advance());
    validate_solution(inst, ls.solution());
    require(ls.solution().routes.size() == 1 && ls.solution().cost == 12);

    // Capacity-infeasible relocate must still count toward evaluated() and keep solution intact.
    Instance full = make_instance({{0, 0, 0}, {5, 0, 2}, {6, 0, 2}}, 2);
    LocalSearch reject(full, nn, {{{1}, {2}}, 22});
    require(reject.advance() && reject.evaluated() == 1 && reject.solution().cost == 22);
}

void test_inter_route_swap() {
    // Both routes are full so only inter-route Swap can improve.
    Instance inst = make_instance(
        {{0, 0, 0}, {10, 0, 1}, {-10, 0, 1}, {11, 0, 1}, {-11, 0, 1}}, 2);
    Neighbors nn = nearest(inst, 20);
    LocalSearch ls(inst, nn, {{{1, 2}, {3, 4}}, 84});
    while (ls.solution().cost == 84 && ls.advance()) {}
    validate_solution(inst, ls.solution());
    require(ls.solution().cost == 44);
}

void test_intra_route_two_opt() {
    // Single route: only intra-route 2-opt applies, including segments touching depot edges.
    Instance inst = make_instance(
        {{0, 0, 0}, {1, 0, 1}, {10, 0, 1}, {2, 0, 1}, {11, 0, 1}}, 4);
    Neighbors nn = nearest(inst, 20);
    LocalSearch ls(inst, nn, {{{1, 2, 3, 4}}, 38});
    validate_solution(inst, ls.solution());
    while (ls.advance()) {
        validate_solution(inst, ls.solution());
    }
    require(ls.solution().cost == 22 && ls.exhausted());
}

int test_random_local_search_moves(std::mt19937_64& rng) {
    Route tour(12);
    std::iota(tour.begin(), tour.end(), Node{1});
    int accepted = 0;

    for (int trial = 0; trial < 70; ++trial) {
        std::vector<Customer> nodes{{0, 0, 0}};
        for (Node k = 1; k <= 12; ++k) {
            nodes.push_back({
                static_cast<Cost>(rng() % 41) - 20,
                static_cast<Cost>(rng() % 41) - 20,
                static_cast<Cost>(1 + rng() % 4),
            });
        }

        Instance inst = make_instance(nodes, 12);
        Neighbors nn = nearest(inst, 8);
        std::shuffle(tour.begin(), tour.end(), rng);

        LocalSearch ls(inst, nn, split(inst, tour));
        Cost prev_cost = ls.solution().cost;
        while (ls.advance()) {
            const Cost now = ls.solution().cost;
            require(now <= prev_cost);
            if (now < prev_cost) {
                ++accepted;
                validate_solution(inst, ls.solution());
            }
            prev_cost = now;
        }
        validate_solution(inst, ls.solution());
    }
    return accepted;
}

void test_ma_ls_prob_and_uncapped() {
    Instance inst = make_instance(
        {{0, 0, 0}, {1, 0, 2}, {9, 0, 2}, {10, 0, 2}, {11, 0, 2}, {-4, 5, 2}, {-5, 6, 2}}, 6);

    // ls_prob = 0 must match pure GA identically (same RNG stream, zero LS runs).
    SearchConfig base_cfg;
    base_cfg.seed = 42;
    base_cfg.steps = 50;
    base_cfg.population = 10;
    base_cfg.neighbors = 5;

    const SearchResult ga_res = run_ga(inst, base_cfg, {});
    SearchConfig ma0_cfg = base_cfg;
    ma0_cfg.ls_prob = 0.0;
    const SearchResult ma0_res = run_ma(inst, ma0_cfg, {});
    require(ma0_res.ls_runs == 0 && ma0_res.evaluations == 0);
    require(ma0_res.best.cost == ga_res.best.cost && ma0_res.best.routes == ga_res.best.routes);

    // ls_prob = 1 must run LS on every step.
    SearchConfig ma1_cfg = base_cfg;
    ma1_cfg.ls_prob = 1.0;
    ma1_cfg.ls_cap = 0; // run to local optimum
    const SearchResult ma1_res = run_ma(inst, ma1_cfg, {});
    validate_solution(inst, ma1_res.best);
    require(ma1_res.ls_runs == base_cfg.steps && ma1_res.evaluations > 0);

    // Fractional ls_prob must be deterministic and trigger on a strict subset of steps.
    SearchConfig map_cfg = base_cfg;
    map_cfg.ls_prob = 0.25;
    map_cfg.ls_cap = 0;
    const SearchResult run1 = run_ma(inst, map_cfg, {});
    const SearchResult run2 = run_ma(inst, map_cfg, {});
    validate_solution(inst, run1.best);
    require(run1.ls_runs > 0 && run1.ls_runs < base_cfg.steps);
    require(run1.ls_runs == run2.ls_runs && run1.evaluations == run2.evaluations);
    require(run1.best.cost == run2.best.cost && run1.best.routes == run2.best.routes);
}

} // namespace

int main() {
    std::mt19937_64 rng(123);
    test_crossovers_and_mutations(rng);
    test_relocate_and_capacity();
    test_inter_route_swap();
    test_intra_route_two_opt();
    const int accepted = test_random_local_search_moves(rng);
    require(accepted > 0);
    test_ma_ls_prob_and_uncapped();
    std::cout << "Checked 200 OX/PMX/CX + mutations; validated " << accepted
              << " accepted random moves\n";
    return 0;
}
