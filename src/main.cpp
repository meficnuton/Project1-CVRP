#include "cvrp.hpp"
#include "search.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace cvrp;
namespace fs = std::filesystem;

constexpr auto kUsage =
    "Usage:\n"
    "  cvrp solve INSTANCE --method savings|split|ga|multistart|ma --out FILE\n"
    "    split: --tour ID,ID,...\n"
    "    ga/multistart/ma: [--steps N] [--cpu-seconds S] [--seed N]\n"
    "      [--population N] [--neighbors N] [--ls-cap N] [--ls-prob P]\n"
    "      [--ls-mode basic|extended|swapstar] [--diversity none|dedup|biased]\n"
    "      [--init-ls 0|1] [--restart-patience N]\n"
    "      [--infeasible 0|1] [--repair-prob P] [--target-feasible P]\n"
    "      [--crossover ox|pmx|cx] [--mutation swap|inversion|insertion]\n"
    "      [--milestones S1,S2,... --milestone-prefix PREFIX] [--log FILE]\n"
    "  cvrp validate INSTANCE FILE\n";

std::ifstream open_input(const char* path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(std::string("cannot open input: ") + path);
    }
    return in;
}

Route parse_tour(std::string_view text, const Instance& inst) {
    Route tour;
    const Cost num_customers = static_cast<Cost>(inst.nodes.size() - 1);
    for (;;) {
        const auto comma = text.find(',');
        const auto token = text.substr(0, comma);
        Cost id{};
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size()) {
            throw std::runtime_error("invalid tour ID");
        }
        if (id < 1 || id > num_customers) {
            throw std::runtime_error("unknown customer in tour");
        }
        tour.push_back(static_cast<Node>(id));
        if (tour.size() >= inst.nodes.size()) {
            throw std::runtime_error("too many IDs in tour");
        }
        if (comma == std::string_view::npos) {
            return tour;
        }
        text.remove_prefix(comma + 1);
    }
}

std::uint64_t parse_uint(std::string_view s) {
    std::uint64_t value{};
    const auto res = std::from_chars(s.data(), s.data() + s.size(), value);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) {
        throw std::runtime_error("invalid unsigned integer");
    }
    return value;
}

double parse_positive_double(std::string_view s, const char* what) {
    if (s.empty()) {
        throw std::runtime_error(what);
    }
    std::size_t end = 0;
    const std::string text(s);
    const double val = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(val) || val <= 0.0) {
        throw std::runtime_error(what);
    }
    return val;
}

std::vector<std::pair<std::string, double>> parse_milestones(std::string_view text) {
    std::vector<std::pair<std::string, double>> out;
    double prev = 0.0;
    for (;;) {
        const auto comma = text.find(',');
        const auto token = text.substr(0, comma);
        const double val = parse_positive_double(token, "invalid --milestones value");
        if (val <= prev) {
            throw std::runtime_error("--milestones values must be strictly increasing");
        }
        out.emplace_back(std::string(token), val);
        prev = val;
        if (comma == std::string_view::npos) {
            return out;
        }
        text.remove_prefix(comma + 1);
    }
}

bool same_path(const fs::path& a, const fs::path& b) {
    return fs::weakly_canonical(a) == fs::weakly_canonical(b) ||
           (fs::exists(a) && fs::exists(b) && fs::equivalent(a, b));
}

struct SolveOptions {
    const char* instance_path = nullptr;
    std::string_view method;
    const char* out_path = nullptr;
    const char* tour_arg = nullptr;
    const char* log_path = nullptr;
    const char* milestone_prefix = nullptr;
    std::vector<std::pair<std::string, double>> milestones;
    SearchConfig cfg;
    double cpu_budget = 0.0;
    bool stochastic = false;
};

SolveOptions parse_solve_options(int argc, char** argv) {
    if (argc < 7 || (argc - 3) % 2 != 0) {
        throw std::runtime_error(kUsage);
    }

    SolveOptions opts;
    opts.instance_path = argv[2];
    bool has_search_options = false;
    std::set<std::string_view> seen_flags;

    for (int i = 3; i < argc; i += 2) {
        const std::string_view flag(argv[i]);
        const char* val = argv[i + 1];
        if (!seen_flags.insert(flag).second || !val[0]) {
            throw std::runtime_error("empty or repeated option");
        }

        if (flag == "--method") {
            opts.method = val;
        } else if (flag == "--out") {
            opts.out_path = val;
        } else if (flag == "--tour") {
            opts.tour_arg = val;
        } else {
            has_search_options = true;
            if (flag == "--log") {
                opts.log_path = val;
            } else if (flag == "--milestones") {
                opts.milestones = parse_milestones(val);
            } else if (flag == "--milestone-prefix") {
                opts.milestone_prefix = val;
            } else if (flag == "--steps") {
                opts.cfg.steps = parse_uint(val);
            } else if (flag == "--seed") {
                opts.cfg.seed = parse_uint(val);
            } else if (flag == "--ls-cap") {
                opts.cfg.ls_cap = parse_uint(val);
            } else if (flag == "--ls-prob") {
                std::size_t end = 0;
                const std::string text(val);
                opts.cfg.ls_prob = std::stod(text, &end);
                if (end != text.size() || !std::isfinite(opts.cfg.ls_prob) ||
                    opts.cfg.ls_prob < 0.0 || opts.cfg.ls_prob > 1.0) {
                    throw std::runtime_error("invalid --ls-prob (expected value in [0, 1])");
                }
            } else if (flag == "--ls-mode") {
                const std::string_view kind(val);
                if (kind == "basic") {
                    opts.cfg.ls_mode = LSMode::Basic;
                } else if (kind == "extended") {
                    opts.cfg.ls_mode = LSMode::Extended;
                } else if (kind == "swapstar") {
                    opts.cfg.ls_mode = LSMode::SwapStar;
                } else {
                    throw std::runtime_error(
                        "unknown --ls-mode (expected basic|extended|swapstar)");
                }
            } else if (flag == "--diversity") {
                const std::string_view kind(val);
                if (kind == "none") {
                    opts.cfg.diversity = DiversityMode::None;
                } else if (kind == "dedup") {
                    opts.cfg.diversity = DiversityMode::Dedup;
                } else if (kind == "biased") {
                    opts.cfg.diversity = DiversityMode::Biased;
                } else {
                    throw std::runtime_error("unknown --diversity (expected none|dedup|biased)");
                }
            } else if (flag == "--init-ls") {
                const std::string_view kind(val);
                if (kind == "0") {
                    opts.cfg.init_ls = false;
                } else if (kind == "1") {
                    opts.cfg.init_ls = true;
                } else {
                    throw std::runtime_error("invalid --init-ls (expected 0|1)");
                }
            } else if (flag == "--restart-patience") {
                opts.cfg.restart_patience = parse_uint(val);
            } else if (flag == "--infeasible") {
                const std::string_view kind(val);
                if (kind == "0") {
                    opts.cfg.infeasible_search = false;
                } else if (kind == "1") {
                    opts.cfg.infeasible_search = true;
                } else {
                    throw std::runtime_error("invalid --infeasible (expected 0|1)");
                }
            } else if (flag == "--repair-prob") {
                std::size_t end = 0;
                const std::string text(val);
                opts.cfg.repair_prob = std::stod(text, &end);
                if (end != text.size() || !std::isfinite(opts.cfg.repair_prob) ||
                    opts.cfg.repair_prob < 0.0 || opts.cfg.repair_prob > 1.0) {
                    throw std::runtime_error("invalid --repair-prob (expected value in [0, 1])");
                }
            } else if (flag == "--target-feasible") {
                std::size_t end = 0;
                const std::string text(val);
                opts.cfg.target_feasible = std::stod(text, &end);
                if (end != text.size() || !std::isfinite(opts.cfg.target_feasible) ||
                    opts.cfg.target_feasible <= 0.0 || opts.cfg.target_feasible >= 1.0) {
                    throw std::runtime_error(
                        "invalid --target-feasible (expected value in (0, 1))");
                }
            } else if (flag == "--crossover") {
                const std::string_view kind(val);
                if (kind == "ox") {
                    opts.cfg.crossover = Crossover::OX;
                } else if (kind == "pmx") {
                    opts.cfg.crossover = Crossover::PMX;
                } else if (kind == "cx") {
                    opts.cfg.crossover = Crossover::CX;
                } else {
                    throw std::runtime_error("unknown --crossover (expected ox|pmx|cx)");
                }
            } else if (flag == "--mutation") {
                const std::string_view kind(val);
                if (kind == "swap") {
                    opts.cfg.mutation = Mutation::Swap;
                } else if (kind == "inversion") {
                    opts.cfg.mutation = Mutation::Inversion;
                } else if (kind == "insertion") {
                    opts.cfg.mutation = Mutation::Insertion;
                } else {
                    throw std::runtime_error("unknown --mutation (expected swap|inversion|insertion)");
                }
            } else if (flag == "--population" || flag == "--neighbors") {
                const std::uint64_t n = parse_uint(val);
                if (n == 0 || n > 3000) {
                    throw std::runtime_error("population/neighbors outside supported range");
                }
                if (flag == "--population") {
                    opts.cfg.population = static_cast<std::size_t>(n);
                } else {
                    opts.cfg.neighbors = static_cast<std::size_t>(n);
                }
            } else if (flag == "--cpu-seconds") {
                opts.cpu_budget = parse_positive_double(val, "invalid CPU budget");
            } else {
                throw std::runtime_error("unknown option: " + std::string(flag));
            }
        }
    }

    opts.stochastic = (opts.method == "ga" || opts.method == "multistart" || opts.method == "ma");
    const bool deterministic = (opts.method == "savings" || opts.method == "split");
    if (!opts.out_path || (!opts.stochastic && (has_search_options || !deterministic))) {
        throw std::runtime_error(kUsage);
    }
    if (opts.cpu_budget > 0.0 && !seen_flags.count("--steps")) {
        opts.cfg.steps = std::numeric_limits<std::uint64_t>::max();
    }
    if (seen_flags.count("--ls-prob") && opts.method != "ma") {
        throw std::runtime_error("--ls-prob is only valid for --method ma");
    }
    if (seen_flags.count("--ls-mode") && opts.method != "multistart" && opts.method != "ma") {
        throw std::runtime_error("--ls-mode is only valid for --method multistart or ma");
    }
    if ((seen_flags.count("--diversity") || seen_flags.count("--init-ls") ||
         seen_flags.count("--restart-patience") || seen_flags.count("--infeasible") ||
         seen_flags.count("--repair-prob") || seen_flags.count("--target-feasible")) &&
        opts.method != "ma") {
        throw std::runtime_error(
            "--diversity/--init-ls/--restart-patience/--infeasible/--repair-prob/--target-feasible are only valid for --method ma");
    }
    if ((seen_flags.count("--crossover") || seen_flags.count("--mutation")) &&
        opts.method != "ga" && opts.method != "ma") {
        throw std::runtime_error("--crossover/--mutation are only valid for --method ga or ma");
    }
    if (seen_flags.count("--milestones") != seen_flags.count("--milestone-prefix")) {
        throw std::runtime_error("--milestones and --milestone-prefix must be specified together");
    }
    if (opts.cpu_budget > 0.0 && !opts.milestones.empty() &&
        opts.milestones.back().second > opts.cpu_budget) {
        throw std::runtime_error("--milestones cannot exceed --cpu-seconds");
    }
    if ((opts.method == "split") != static_cast<bool>(opts.tour_arg)) {
        throw std::runtime_error("specify --tour only and always for split");
    }
    if (same_path(opts.out_path, opts.instance_path) ||
        (opts.log_path && (same_path(opts.log_path, opts.instance_path) ||
                           same_path(opts.log_path, opts.out_path)))) {
        throw std::runtime_error("instance, solution and log paths must be distinct");
    }
    if (!opts.milestones.empty()) {
        const std::string prefix(opts.milestone_prefix);
        const fs::path summary_path(prefix + "_milestones.csv");
        if (same_path(summary_path, opts.instance_path) ||
            same_path(summary_path, opts.out_path) ||
            (opts.log_path && same_path(summary_path, opts.log_path))) {
            throw std::runtime_error("milestone paths must be distinct from instance/out/log");
        }
        for (const auto& [tok, _] : opts.milestones) {
            const fs::path sol_path(prefix + "_" + tok + "s.sol");
            if (same_path(sol_path, opts.instance_path) ||
                same_path(sol_path, opts.out_path) ||
                (opts.log_path && same_path(sol_path, opts.log_path))) {
                throw std::runtime_error("milestone paths must be distinct from instance/out/log");
            }
        }
    }
    return opts;
}

void handle_validate(int argc, char** argv) {
    if (argc != 4) {
        throw std::runtime_error(kUsage);
    }
    auto vrp_in = open_input(argv[2]);
    const Instance inst = read_instance(vrp_in);
    auto sol_in = open_input(argv[3]);
    const Solution sol = validate(sol_in, inst);
    std::cout << "VALID cost=" << sol.cost << " routes=" << sol.routes.size() << '\n';
}

void handle_solve(int argc, char** argv) {
    const SolveOptions opts = parse_solve_options(argc, argv);

    auto vrp_in = open_input(opts.instance_path);
    Instance inst = read_instance(vrp_in);
    const Route tour = opts.tour_arg ? parse_tour(opts.tour_arg, inst) : Route{};

    // Measure internal CPU time: includes distance matrix prep and search, excludes file I/O.
    const double start_cpu = opts.stochastic ? process_cpu_seconds() : 0.0;
    inst.prepare_distances();

    Solution sol;
    if (opts.stochastic) {
        struct LogEvent {
            std::uint64_t step;
            double cpu_seconds;
            Cost cost;
            std::size_t routes;
        };
        struct MilestoneSnap {
            bool reached{false};
            std::uint64_t step{0};
            double cpu_seconds{0.0};
            Solution sol;
        };

        std::vector<LogEvent> events;
        std::vector<MilestoneSnap> milestone_snaps(opts.milestones.size());
        Solution accepted_best;
        bool has_accepted_best = false;
        bool expired = false;
        std::uint64_t poll_counter = 0;

        const auto elapsed = [start_cpu] { return process_cpu_seconds() - start_cpu; };

        const auto on_improve = [&](std::uint64_t step, const Solution& best) {
            const double t = elapsed();
            if (opts.cpu_budget > 0.0 && t > opts.cpu_budget) {
                expired = true;
                return;
            }
            if (!has_accepted_best || best.cost < accepted_best.cost) {
                accepted_best = best;
                has_accepted_best = true;
            }
            if (opts.log_path) {
                events.push_back({step, t, best.cost, best.routes.size()});
            }
            for (std::size_t i = 0; i < opts.milestones.size(); ++i) {
                if (t <= opts.milestones[i].second) {
                    milestone_snaps[i] = {true, step, t, best};
                }
            }
        };

        const auto stop_check = [&]() -> bool {
            if (opts.cpu_budget <= 0.0) {
                return false;
            }
            if (expired) {
                return true;
            }
            if ((poll_counter++ & 511ULL) == 0ULL) {
                if (elapsed() >= opts.cpu_budget) {
                    expired = true;
                }
            }
            return expired;
        };

        SearchResult result = search(inst, std::string(opts.method), opts.cfg, on_improve, stop_check);
        const double total_cpu = elapsed();

        if (opts.log_path) {
            std::ofstream csv(opts.log_path);
            csv << "step,cpu_seconds,cost,routes\n" << std::fixed << std::setprecision(9);
            for (const auto& ev : events) {
                csv << ev.step << ',' << ev.cpu_seconds << ',' << ev.cost << ',' << ev.routes << '\n';
            }
            csv.close();
            if (!csv) {
                throw std::runtime_error("cannot write incumbent log");
            }
        }
        if (!has_accepted_best || accepted_best.routes.empty()) {
            throw std::runtime_error("no feasible incumbent within budget");
        }

        if (!opts.milestones.empty()) {
            const std::string prefix(opts.milestone_prefix);
            std::ofstream ms_csv(prefix + "_milestones.csv");
            ms_csv << "milestone_seconds,reached,step,cpu_seconds,cost,routes,sol_path\n"
                   << std::fixed << std::setprecision(9);
            for (std::size_t i = 0; i < opts.milestones.size(); ++i) {
                const auto& [tok, _] = opts.milestones[i];
                const auto& snap = milestone_snaps[i];
                if (snap.reached) {
                    const std::string sol_path = prefix + "_" + tok + "s.sol";
                    std::ofstream ms_out(sol_path);
                    if (!ms_out) {
                        throw std::runtime_error("cannot open milestone output: " + sol_path);
                    }
                    write_solution(ms_out, snap.sol);
                    ms_out.close();
                    if (!ms_out) {
                        throw std::runtime_error("failed to close milestone output");
                    }
                    ms_csv << tok << ",1," << snap.step << ',' << snap.cpu_seconds << ','
                           << snap.sol.cost << ',' << snap.sol.routes.size() << ',' << sol_path
                           << '\n';
                } else {
                    ms_csv << tok << ",0,,,,,\n";
                }
            }
            ms_csv.close();
            if (!ms_csv) {
                throw std::runtime_error("cannot write milestone summary");
            }
        }

        sol = std::move(accepted_best);
        std::cout << "cpu_seconds=" << total_cpu
                  << " steps=" << result.steps
                  << " evaluations=" << result.evaluations
                  << " ls_runs=" << result.ls_runs
                  << " seed=" << opts.cfg.seed << '\n';
    } else {
        sol = (opts.method == "split") ? split(inst, tour) : savings(inst);
    }

    std::ofstream out(opts.out_path);
    if (!out) {
        throw std::runtime_error(std::string("cannot open output: ") + opts.out_path);
    }
    write_solution(out, sol);
    out.close();
    if (!out) {
        throw std::runtime_error("failed to close output");
    }
    std::cout << "cost=" << sol.cost << " routes=" << sol.routes.size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << kUsage;
            return 0;
        }
        if (argc < 3) {
            throw std::runtime_error(kUsage);
        }

        const std::string_view cmd(argv[1]);
        if (cmd == "validate") {
            handle_validate(argc, argv);
        } else if (cmd == "solve") {
            handle_solve(argc, argv);
        } else {
            throw std::runtime_error(kUsage);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
