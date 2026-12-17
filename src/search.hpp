#pragma once

#include "cvrp.hpp"

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace cvrp {

using Neighbors = std::vector<Route>;
using Observe = std::function<void(std::uint64_t, const Solution&)>;
using Stop = std::function<bool()>;

Neighbors nearest(const Instance& inst, std::size_t k);

enum class LSMode { Basic, Extended, SwapStar };
enum class DiversityMode { None, Dedup, Biased };

Cost total_excess_load(const Instance& inst, const Solution& sol);

// Resumable first-improvement local search with per-route modification timestamps
// and rotating customer cursor (0 false-skip).
// Each advance() call evaluates at most one candidate move (or one route-pair in SWAP*).
class LocalSearch {
public:
    LocalSearch(const Instance& inst, const Neighbors& neighbors, Solution initial,
                LSMode mode = LSMode::Basic, double capacity_penalty = 0.0);

    bool advance();
    void run(std::uint64_t eval_cap, const Stop& stop,
             const std::function<void(const Solution&)>& on_improve = {});
    bool exhausted() const { return done_; }
    std::uint64_t evaluated() const { return evaluated_; }
    Cost excess_load() const { return excess_load_; }
    bool is_feasible() const { return excess_load_ == 0; }
    const Solution& solution() const { return sol_; }

private:
    struct Location {
        Node route;
        Node pos;
    };

    struct MoveResult {
        bool accepted{false};
        Cost delta_dist{0};
        Cost delta_excess{0};
    };

    struct Sector {
        std::uint16_t start{0};
        std::uint16_t end{0};
    };

    struct Top3Insert {
        Cost cost[3]{0, 0, 0};
        Node slot[3]{0, 0, 0};
        int count{0};

        void push(Cost c, Node s) {
            int pos = count;
            while (pos > 0 && c < cost[pos - 1]) {
                if (pos < 3) {
                    cost[pos] = cost[pos - 1];
                    slot[pos] = slot[pos - 1];
                }
                --pos;
            }
            if (pos < 3) {
                cost[pos] = c;
                slot[pos] = s;
                if (count < 3) {
                    ++count;
                }
            }
        }
    };

    const Instance& inst_;
    const Neighbors& neighbors_;
    Solution sol_;
    LSMode mode_;
    Cost penalty_scaled_{0};
    Cost max_load_{0};
    Cost excess_load_{0};
    std::vector<Cost> loads_;
    std::vector<std::vector<Cost>> prefix_loads_;
    std::vector<Location> location_;
    std::vector<std::uint64_t> route_mod_;
    std::vector<std::uint64_t> cust_tested_;

    std::vector<std::uint16_t> polar_angle_;
    std::vector<Sector> route_sector_;
    std::vector<std::uint64_t> route_ss_tested_;
    std::vector<std::uint64_t> route_ss_mark_;
    std::vector<Node> ss_candidates_;
    std::vector<Cost> ss_rem_u_;
    std::vector<Cost> ss_rem_v_;
    std::vector<Top3Insert> ss_top3_u_;
    std::vector<Top3Insert> ss_top3_v_;
    bool in_swap_star_{false};
    Node ss_r1_{0};
    std::size_t ss_cand_idx_{0};
    std::uint64_t ss_scan_start_{1};
    std::uint64_t route_ss_stamp_{0};

    std::uint64_t move_clock_{1};
    std::uint64_t customer_scan_start_{1};
    Node stale_customers_{0};
    Node customer_{1};
    Node neighbor_idx_{0};
    int sub_step_{0};
    std::uint64_t evaluated_{0};
    bool done_{false};

    void init_state();
    void rebuild_route(Node r);
    void remove_empty_route(Node r);
    void seek();
    void build_swap_star_candidates(Node r1);
    void seek_swap_star();
    bool is_substep_applicable(Node a, Node b, int sub_step) const;
    MoveResult eval_and_apply_substep(Node a, Node b, int sub_step);

    Cost excess_of(Cost load) const {
        return load > inst_.capacity ? (load - inst_.capacity) : Cost{0};
    }
    bool would_collapse_to_single_overloaded(Cost l1, Cost l2) const {
        return sol_.routes.size() == 2 && (l1 == 0 || l2 == 0) && (l1 + l2 > inst_.capacity);
    }
    Cost penalized_delta(Cost delta_dist, Cost delta_excess) const;
    void compute_polar_angles();
    Sector compute_route_sector(const Route& route) const;
    static bool sectors_overlap(Sector a, Sector b);
    bool try_swap_star_pair(Node r1, Node r2);

    MoveResult try_inter_relocate(Node a, Node b, bool after);
    MoveResult try_inter_swap(Node a, Node b);
    MoveResult try_two_opt_star_cut(Node a, Node b, bool reverse_join);
    MoveResult try_two_opt_star_head_head(Node a, Node b);
    MoveResult try_two_opt_star_tail_head(Node first, Node second);
    MoveResult try_two_opt_star_depot_cut(Node depot_head_cust, Node cut_cust, bool reverse_join);
    MoveResult try_inter_or_opt2(Node a, Node b, bool after, bool reverse_seg);

    MoveResult try_intra_two_opt(Node a, Node b);
    MoveResult try_intra_relocate(Node a, Node b, bool after);
    MoveResult try_intra_swap(Node a, Node b);
    MoveResult try_intra_or_opt2(Node a, Node b, bool after, bool reverse_seg);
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
double broken_pairs_distance(const Solution& a, const Solution& b, Node num_customers);

struct SearchConfig {
    std::uint64_t seed{1};
    std::uint64_t steps{100};
    std::uint64_t ls_cap{1000}; // 0 = run local search until local optimum
    double ls_prob{1.0};        // probability of applying local search to each MA offspring
    std::size_t population{24};
    std::size_t neighbors{20};
    Crossover crossover{Crossover::OX};
    Mutation mutation{Mutation::Swap};
    LSMode ls_mode{LSMode::Basic};
    DiversityMode diversity{DiversityMode::None};
    bool init_ls{false};
    std::uint64_t restart_patience{0}; // 0 = disabled
    bool infeasible_search{false};
    double repair_prob{0.5};
    double target_feasible{0.2};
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
