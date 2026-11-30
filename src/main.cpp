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
    "      [--crossover ox|pmx|cx] [--mutation swap|inversion|insertion] [--log FILE]\n"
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
                std::size_t end = 0;
                const std::string text(val);
                opts.cpu_budget = std::stod(text, &end);
                if (end != text.size() || !std::isfinite(opts.cpu_budget) || opts.cpu_budget <= 0.0) {
                    throw std::runtime_error("invalid CPU budget");
                }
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
    if ((seen_flags.count("--crossover") || seen_flags.count("--mutation")) &&
        opts.method != "ga" && opts.method != "ma") {
        throw std::runtime_error("--crossover/--mutation are only valid for --method ga or ma");
    }
    if ((opts.method == "split") != static_cast<bool>(opts.tour_arg)) {
        throw std::runtime_error("specify --tour only and always for split");
    }
    if (same_path(opts.out_path, opts.instance_path) ||
        (opts.log_path && (same_path(opts.log_path, opts.instance_path) ||
                           same_path(opts.log_path, opts.out_path)))) {
        throw std::runtime_error("instance, solution and log paths must be distinct");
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
        std::vector<LogEvent> events;
        const auto elapsed = [start_cpu] { return process_cpu_seconds() - start_cpu; };

        const auto on_improve = [&](std::uint64_t step, const Solution& best) {
            if (opts.log_path) {
                events.push_back({step, elapsed(), best.cost, best.routes.size()});
            }
        };
        const auto stop_check = [&] {
            return opts.cpu_budget > 0.0 && elapsed() >= opts.cpu_budget;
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
        if (result.best.routes.empty()) {
            throw std::runtime_error("no feasible incumbent within budget");
        }

        sol = std::move(result.best);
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
