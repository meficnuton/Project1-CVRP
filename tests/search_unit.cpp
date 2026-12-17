#include "search.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using namespace cvrp;

void require_at(bool cond, int line) {
    if (!cond) {
        throw std::runtime_error("search invariant failed at line " + std::to_string(line));
    }
}
#define require(cond) require_at((cond), __LINE__)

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

void test_extended_two_opt_star_and_merges() {
    // 1. 2-opt* straight cut: routes [1, 2] (top y=+10) and [3, 4] (bottom y=-10)
    // where 1,3 are at x=1 and 2,4 are at x=10, but wait: straight swap of tails connects 1->4 and 3->2.
    // Let 1=(1,10), 2=(1,-10), 3=(2,-10), 4=(2,10), cap=2, demand=1 each.
    // Routes [1,4] (y=+10, cost 11+1+10=22? Wait: dist(0,1)=10, dist(1,4)=1, dist(4,0)=10 -> 21? Let's compute!).
    // Actually: route A = [1=(2,10), 2=(2,-10)] -> crosses! Route B = [3=(1,-10), 4=(1,10)].
    // Straight 2-opt* after 1 and 3 swaps tails -> [1, 4] and [3, 2], uncrossing both!
    Instance inst_cross = make_instance(
        {{0, 0, 0}, {2, 10, 1}, {2, -10, 1}, {1, -10, 1}, {1, 10, 1}}, 2);
    Neighbors nn_cross = nearest(inst_cross, 4);
    // Exact distances: (0->1)=10, (1->2)=20, (2->0)=10 => 40; (0->3)=10, (3->4)=20, (4->0)=10 => 40. Total=80.
    // Straight [1, 4]: 10 + 1 + 10 = 21. [3, 2]: 10 + 1 + 10 = 21. Total = 42.
    LocalSearch ls_cross(inst_cross, nn_cross, {{{1, 2}, {3, 4}}, 80}, LSMode::Extended);
    while (ls_cross.advance()) {
        validate_solution(inst_cross, ls_cross.solution());
    }
    require(ls_cross.solution().cost <= 42);

    // 2. 2-opt* head-head merge (pos_a == 0 && pos_b == 0):
    // 1=(10,0), 2=(11,0) and 3=(9,0), 4=(8,0), capacity=4.
    // Routes [1, 2] and [3, 4]: head-head merge rev([1,2]) + [3,4] = [2, 1, 3, 4] -> cost 22!
    Instance inst_hh = make_instance(
        {{0, 0, 0}, {10, 0, 1}, {11, 0, 1}, {9, 0, 1}, {8, 0, 1}}, 4);
    Neighbors nn_hh = nearest(inst_hh, 4);
    LocalSearch ls_hh(inst_hh, nn_hh, {{{1, 2}, {3, 4}}, 40}, LSMode::Extended);
    while (ls_hh.advance()) {
        validate_solution(inst_hh, ls_hh.solution());
    }
    require(ls_hh.solution().routes.size() == 1 && ls_hh.solution().cost == 22);

    // 3. 2-opt* tail-tail merge (next_a == 0 && next_b == 0):
    // Routes [2, 1] and [4, 3]: tail-tail merges [2, 1, 3, 4] -> cost 22!
    LocalSearch ls_tt(inst_hh, nn_hh, {{{2, 1}, {4, 3}}, 40}, LSMode::Extended);
    while (ls_tt.advance()) {
        validate_solution(inst_hh, ls_tt.solution());
    }
    require(ls_tt.solution().routes.size() == 1 && ls_tt.solution().cost == 22);

    // 4. 2-opt* depot cut (pos_a == 0 && next_b != 0):
    // A=[1] at (5,0) d=1, B=[2=(4,0), 3=(6,0)] d=1,1, cap=2.
    //Wait: if cap=2, A+B cannot merge (load 3 > 2), and Relocate(1) into B fails (load 3 > 2),
    // Swap(1, 2) or 2-opt* depot cut B[0..0]+A = [2, 1] (cost 10) and [3] (cost 12) = 22 vs [1](10)+[2,3](12)=22.
    // Better: A=[1=(4,0), 2=(5,0)] (d=1,1, load=2), B=[3=(3,0), 4=(10,0)] (d=1,2, load=3), cap=3!
    // Old cost: A=[1,2]=4+1+5=10, B=[3,4]=3+7+10=20, total=30.
    // Note load(A)+load(B)=5 > 3, Relocate(3 or 4) fails or gives: wait 3 into A (load 3<=3) -> [3,1,2] and [4].
    // Depot cut on A (pos=0) and B (pos=0, next=4): [3] (load 1) and rev(A)+[4] = [2,1,4] (load 4 > 3, infeasible),
    // straight B[0..0]+A = [3,1,2] (load 3<=3, cost 3+1+1+5=10) and [4] (cost 20) -> 30.
    // Put 4 at (10,10) so d(0,4)=14, d(3,4)=floor(sqrt(49+100)+0.5)=12: old B=3+12+14=29, A=10, total=39.
    // Straight depot cut: [3,1,2]=10, [4]=28 -> 38 < 39!
    Instance inst_dc = make_instance(
        {{0, 0, 0}, {4, 0, 1}, {5, 0, 1}, {3, 0, 1}, {10, 10, 2}}, 3);
    Neighbors nn_dc = nearest(inst_dc, 4);
    LocalSearch ls_dc(inst_dc, nn_dc, {{{1, 2}, {3, 4}}, 39}, LSMode::Extended);
    while (ls_dc.advance()) {
        validate_solution(inst_dc, ls_dc.solution());
    }
    require(ls_dc.solution().cost <= 38);
}

void test_extended_intra_and_or_opt2() {
    // Intra-route Swap(1,1) non-adjacent & Or-opt(2):
    // Route [1=(10,0), 2=(11,0), 3=(5,0), 4=(12,0), 5=(13,0)], cap=10, demand=1 each.
    // Segment (4,5) moved after 2, or 3 moved to front -> optimal tour on line [3,1,2,4,5] has cost 26.
    Instance inst = make_instance(
        {{0, 0, 0}, {10, 0, 1}, {11, 0, 1}, {5, 0, 1}, {12, 0, 1}, {13, 0, 1}}, 10);
    Neighbors nn = nearest(inst, 5);
    LocalSearch ls(inst, nn, {{{1, 2, 3, 4, 5}}, 38}, LSMode::Extended);
    while (ls.advance()) {
        validate_solution(inst, ls.solution());
    }
    require(ls.solution().cost == 26);

    // Adjacent Swap guard check (2 nodes on route, plus longer route with adjacent crossings):
    Instance inst2 = make_instance(
        {{0, 0, 0}, {2, 0, 1}, {1, 0, 1}, {3, 0, 1}, {4, 0, 1}}, 4);
    Neighbors nn2 = nearest(inst2, 4);
    LocalSearch ls2(inst2, nn2, {{{1, 2, 3, 4}}, 10}, LSMode::Extended);
    while (ls2.advance()) {
        validate_solution(inst2, ls2.solution());
    }
    require(ls2.solution().cost == 8);
}

void test_zero_false_skip_and_multistart_extended(std::mt19937_64& rng) {
    Route tour(14);
    std::iota(tour.begin(), tour.end(), Node{1});

    for (LSMode mode : {LSMode::Basic, LSMode::Extended}) {
        for (int trial = 0; trial < 30; ++trial) {
            std::vector<Customer> nodes{{0, 0, 0}};
            for (Node k = 1; k <= 14; ++k) {
                nodes.push_back({
                    static_cast<Cost>(rng() % 51) - 25,
                    static_cast<Cost>(rng() % 51) - 25,
                    static_cast<Cost>(1 + rng() % 5),
                });
            }
            Instance inst = make_instance(nodes, 14);
            Neighbors nn = nearest(inst, 8);
            std::shuffle(tour.begin(), tour.end(), rng);
            Solution init = split(inst, tour);

            LocalSearch ls(inst, nn, init, mode);
            ls.run(0, {});
            require(ls.exhausted());
            validate_solution(inst, ls.solution());

            // Fresh LocalSearch starting from ls.solution() resets all timestamps to 0:
            // must find ZERO additional improvements (0 false-skip proof).
            LocalSearch verify_ls(inst, nn, ls.solution(), mode);
            while (verify_ls.advance()) {
                require(verify_ls.solution().cost == ls.solution().cost);
            }
            require(verify_ls.exhausted());
            require(verify_ls.solution().cost == ls.solution().cost);
        }
    }

    // Multi-start LS with Extended mode and uncapped LS.
    Instance inst_ms = make_instance(
        {{0, 0, 0}, {1, 0, 2}, {9, 0, 2}, {10, 0, 2}, {11, 0, 2}, {-4, 5, 2}, {-5, 6, 2}}, 6);
    SearchConfig ms_cfg;
    ms_cfg.seed = 99;
    ms_cfg.steps = 15;
    ms_cfg.ls_cap = 0;
    ms_cfg.neighbors = 5;
    ms_cfg.ls_mode = LSMode::Extended;
    const SearchResult ms_res = run_multistart(inst_ms, ms_cfg, {});
    validate_solution(inst_ms, ms_res.best);
    require(ms_res.ls_runs == 15 && ms_res.evaluations > 0);
}

void test_diversity_and_ma_extended() {
    // Broken-pairs distance invariants: self=0, route reversal=0, route permutation=0, symmetry.
    const Solution a{{{1, 2, 3}, {4}, {5, 6}}, 100};
    const Solution a_rev{{{5, 6}, {3, 2, 1}, {4}}, 100};
    const Solution b{{{1, 3, 2}, {4, 5}, {6}}, 110};
    require(broken_pairs_distance(a, a, 6) == 0.0);
    require(broken_pairs_distance(a, a_rev, 6) == 0.0);
    const double dab = broken_pairs_distance(a, b, 6);
    const double dba = broken_pairs_distance(b, a, 6);
    require(dab > 0.0 && dab <= 1.0 && dab == dba);

    // Determinism & validity of MA with Extended LS, Biased diversity, init_ls, and restart_patience.
    Instance inst = make_instance(
        {{0, 0, 0}, {1, 0, 2}, {9, 0, 2}, {10, 0, 2}, {11, 0, 2}, {-4, 5, 2}, {-5, 6, 2},
         {3, 7, 2}, {-8, -2, 2}}, 6);
    SearchConfig cfg;
    cfg.seed = 77;
    cfg.steps = 40;
    cfg.population = 8;
    cfg.neighbors = 6;
    cfg.ls_cap = 0;
    cfg.ls_prob = 0.5;
    cfg.ls_mode = LSMode::Extended;
    cfg.diversity = DiversityMode::Biased;
    cfg.init_ls = true;
    cfg.restart_patience = 8;

    const SearchResult r1 = run_ma(inst, cfg, {});
    const SearchResult r2 = run_ma(inst, cfg, {});
    validate_solution(inst, r1.best);
    require(r1.best.cost == r2.best.cost && r1.best.routes == r2.best.routes);
    require(r1.evaluations == r2.evaluations && r1.ls_runs == r2.ls_runs);

    // Determinism & validity of MA with Dedup mode (no init_ls).
    SearchConfig dedup_cfg = cfg;
    dedup_cfg.diversity = DiversityMode::Dedup;
    dedup_cfg.init_ls = false;
    dedup_cfg.restart_patience = 0;
    const SearchResult d1 = run_ma(inst, dedup_cfg, {});
    const SearchResult d2 = run_ma(inst, dedup_cfg, {});
    validate_solution(inst, d1.best);
    require(d1.best.cost == d2.best.cost && d1.best.routes == d2.best.routes);
    require(d1.evaluations == d2.evaluations && d1.ls_runs == d2.ls_runs);
}

void test_swap_star_non_adjacent_and_random(std::mt19937_64& rng) {
    // Two full routes (load = 8 = Q) verified exhaustively: Extended LS stays
    // trapped at cost 219, whereas SWAP* finds a non-adjacent exchange <= 208.
    Instance inst = make_instance(
        {{0, 0, 0},
         {-28, 40, 2}, {24, 13, 2}, {-12, 31, 2}, {-21, 39, 2},
         {-23, 24, 2}, {5, 16, 2}, {-24, 17, 2}, {-7, 11, 2}},
        8);
    Neighbors nn = nearest(inst, 8);
    Solution init{{{1, 4, 3, 2}, {6, 5, 7, 8}}, 0};
    // Compute exact cost via route sum.
    for (const auto& r : init.routes) {
        Node prev = 0;
        for (Node v : r) {
            init.cost += inst.dist(prev, v);
            prev = v;
        }
        init.cost += inst.dist(prev, 0);
    }
    require(init.cost == 219);

    LocalSearch ext_ls(inst, nn, init, LSMode::Extended);
    ext_ls.run(0, {});
    require(ext_ls.exhausted());
    validate_solution(inst, ext_ls.solution());
    require(ext_ls.solution().cost == 219);

    LocalSearch ss_ls(inst, nn, ext_ls.solution(), LSMode::SwapStar);
    ss_ls.run(0, {});
    require(ss_ls.exhausted());
    validate_solution(inst, ss_ls.solution());
    require(ss_ls.solution().cost <= 208 && ss_ls.solution().cost < ext_ls.solution().cost);

    // Random instances: every intermediate state must remain valid and reach 0 false-skip.
    Route tour(14);
    std::iota(tour.begin(), tour.end(), Node{1});
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<Customer> nodes{{0, 0, 0}};
        for (Node k = 1; k <= 14; ++k) {
            nodes.push_back({
                static_cast<Cost>(rng() % 51) - 25,
                static_cast<Cost>(rng() % 51) - 25,
                static_cast<Cost>(1 + rng() % 5),
            });
        }
        Instance rinst = make_instance(nodes, 14);
        Neighbors rnn = nearest(rinst, 8);
        std::shuffle(tour.begin(), tour.end(), rng);
        Solution rinit = split(rinst, tour);

        LocalSearch ls(rinst, rnn, rinit, LSMode::SwapStar);
        while (ls.advance()) {
            validate_solution(rinst, ls.solution());
        }
        require(ls.exhausted());

        LocalSearch verify_ls(rinst, rnn, ls.solution(), LSMode::SwapStar);
        while (verify_ls.advance()) {
            require(verify_ls.solution().cost == ls.solution().cost);
        }
        require(verify_ls.exhausted());
    }
}

void test_penalized_ls_repair_and_infeasible_ma() {
    // Tight capacity Q=4: R1=[1, 2] load 4, R2=[3] load 2.
    // Customer 2=(10,1) wants to join R2=[3=(10,0)] (load 4) or swap/merge while
    // overloaded state load=5 is transiently explored under penalty.
    Instance inst = make_instance(
        {{0, 0, 0}, {10, 0, 2}, {20, 0, 2}, {21, 0, 2}, {11, 0, 1}}, 4);
    Neighbors nn = nearest(inst, 4);
    // Start with an already infeasible solution (load 5 > Q=4) and verify:
    // 1) on_improve is NEVER called while excess_load > 0;
    // 2) repair with high penalty restores feasibility and triggers valid on_improve.
    Solution overloaded{{{1, 2, 4}, {3}}, 0};
    for (const auto& r : overloaded.routes) {
        Node prev = 0;
        for (Node v : r) {
            overloaded.cost += inst.dist(prev, v);
            prev = v;
        }
        overloaded.cost += inst.dist(prev, 0);
    }
    require(total_excess_load(inst, overloaded) == 1);

    LocalSearch pen_ls(inst, nn, overloaded, LSMode::SwapStar, 0.01);
    require(!pen_ls.is_feasible());
    bool saw_infeasible_callback = false;
    pen_ls.run(0, {}, [&](const Solution& s) {
        if (total_excess_load(inst, s) != 0) {
            saw_infeasible_callback = true;
        }
        validate_solution(inst, s);
    });
    require(!saw_infeasible_callback);

    LocalSearch repair_ls(inst, nn, pen_ls.solution(), LSMode::SwapStar, 5000.0);
    bool saw_repaired = false;
    repair_ls.run(0, {}, [&](const Solution& s) {
        require(total_excess_load(inst, s) == 0);
        validate_solution(inst, s);
        saw_repaired = true;
    });
    require(repair_ls.is_feasible());
    require(total_excess_load(inst, repair_ls.solution()) == 0);
    validate_solution(inst, repair_ls.solution());
    if (pen_ls.is_feasible()) {
        require(!saw_repaired || repair_ls.solution().cost <= pen_ls.solution().cost);
    } else {
        require(saw_repaired);
    }

    // End-to-end MA with SwapStar + infeasible_search across all diversity modes.
    Instance ma_inst = make_instance(
        {{0, 0, 0}, {1, 0, 2}, {9, 0, 2}, {10, 0, 2}, {11, 0, 2}, {-4, 5, 2}, {-5, 6, 2},
         {3, 7, 2}, {-8, -2, 2}, {14, 1, 2}, {-2, -9, 2}}, 6);
    for (DiversityMode div : {DiversityMode::None, DiversityMode::Dedup, DiversityMode::Biased}) {
        SearchConfig cfg;
        cfg.seed = 2026;
        cfg.steps = 50;
        cfg.population = 8;
        cfg.neighbors = 6;
        cfg.ls_cap = 0;
        cfg.ls_prob = 0.7;
        cfg.ls_mode = LSMode::SwapStar;
        cfg.diversity = div;
        cfg.infeasible_search = true;
        cfg.repair_prob = 0.5;
        cfg.target_feasible = 0.2;

        const SearchResult r1 = run_ma(ma_inst, cfg, {});
        const SearchResult r2 = run_ma(ma_inst, cfg, {});
        validate_solution(ma_inst, r1.best);
        require(r1.best.cost == r2.best.cost && r1.best.routes == r2.best.routes);
        require(r1.evaluations == r2.evaluations && r1.ls_runs == r2.ls_runs);
    }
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
    test_extended_two_opt_star_and_merges();
    test_extended_intra_and_or_opt2();
    test_zero_false_skip_and_multistart_extended(rng);
    test_diversity_and_ma_extended();
    test_swap_star_non_adjacent_and_random(rng);
    test_penalized_ls_repair_and_infeasible_ma();
    std::cout << "Checked 200 OX/PMX/CX + mutations; validated " << accepted
              << " accepted random moves; verified SWAP*, penalized LS/repair, and infeasible MA\n";
    return 0;
}
