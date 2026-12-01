#include "cvrp.hpp"

#include <charconv>
#include <cmath>
#include <istream>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cvrp {
namespace {

constexpr Cost kMaxDimension = 3000;
constexpr Cost kMaxCoord = 1'000'000;
constexpr Cost kMaxCapacity = 1'000'000'000'000LL;

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error(msg);
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

Cost parse_int(std::string_view token, const std::string& context) {
    Cost value{};
    const auto res = std::from_chars(token.data(), token.data() + token.size(), value);
    if (res.ec != std::errc{} || res.ptr != token.data() + token.size()) {
        fail("invalid integer: " + context);
    }
    return value;
}

// CVRPLib Set X reference .sol files may format integer costs with trailing ".000".
Cost parse_reported_cost(std::string_view token) {
    const auto dot = token.find('.');
    if (dot != std::string_view::npos) {
        const auto frac = token.substr(dot + 1);
        if (frac.empty() || frac.find_first_not_of('0') != std::string_view::npos) {
            fail("invalid integer: cost");
        }
        token = token.substr(0, dot);
    }
    return parse_int(token, "cost");
}

std::vector<Cost> parse_numbers(const std::string& line, const std::string& context) {
    std::vector<Cost> values;
    std::istringstream stream(line);
    for (std::string word; stream >> word;) {
        values.push_back(parse_int(word, context));
    }
    return values;
}

// Exact TSPLIB EUC_2D rounding: floor(hypot(dx, dy) + 0.5) via integer sqrt of 4*(dx^2 + dy^2).
// Coordinate bounds (|x|, |y| <= 1e6) guarantee 4*(dx^2 + dy^2) and (k+1)^2 fit in int64.
Cost edge_distance(const Customer& a, const Customer& b) {
    const Cost dx = a.x - b.x;
    const Cost dy = a.y - b.y;
    const Cost scaled = 4 * (dx * dx + dy * dy);
    Cost k = static_cast<Cost>(std::sqrt(static_cast<double>(scaled)));
    while ((k + 1) * (k + 1) <= scaled) {
        ++k;
    }
    while (k * k > scaled) {
        --k;
    }
    return (k + 1) / 2;
}

} // namespace

// Parse CVRPLib Set X TSPLIB .vrp instance (1 depot at ID 1, customers at contiguous IDs 2..DIMENSION).
Instance read_instance(std::istream& in) {
    enum class Stage { Header, Coord, Demand, Depot, Done };
    Stage stage = Stage::Header;

    std::map<std::string, std::string> headers;
    std::map<Cost, std::pair<Cost, Cost>> coords;
    std::map<Cost, Cost> demands;
    std::vector<Cost> depots;
    bool depot_terminated = false;
    Cost dim = 0;
    Cost capacity = 0;

    for (std::string raw_line; std::getline(in, raw_line);) {
        const std::string line = trim(raw_line);
        if (line.empty()) {
            continue;
        }
        if (stage == Stage::Done) {
            fail("unexpected content after EOF");
        }

        if (line == "NODE_COORD_SECTION" && stage == Stage::Header) {
            if (headers["TYPE"] != "CVRP") {
                fail("TYPE must be CVRP");
            }
            if (headers["EDGE_WEIGHT_TYPE"] != "EUC_2D") {
                fail("unsupported EDGE_WEIGHT_TYPE: expected EUC_2D");
            }
            dim = parse_int(headers["DIMENSION"], "DIMENSION");
            capacity = parse_int(headers["CAPACITY"], "CAPACITY");
            if (dim < 2 || dim > kMaxDimension) {
                fail("DIMENSION out of range [2,3000]");
            }
            if (capacity <= 0 || capacity > kMaxCapacity) {
                fail("CAPACITY out of supported range");
            }
            stage = Stage::Coord;
        } else if (line == "DEMAND_SECTION" && stage == Stage::Coord) {
            stage = Stage::Demand;
        } else if (line == "DEPOT_SECTION" && stage == Stage::Demand) {
            stage = Stage::Depot;
        } else if (line == "EOF" && stage == Stage::Depot && depot_terminated) {
            stage = Stage::Done;
        } else if (stage == Stage::Header) {
            const auto sep = line.find(':');
            if (sep == std::string::npos) {
                fail("unsupported header or section: " + line);
            }
            const std::string key = trim(line.substr(0, sep));
            if (key == "COMMENT") {
                continue;
            }
            if (key != "NAME" && key != "TYPE" && key != "EDGE_WEIGHT_TYPE" &&
                key != "DIMENSION" && key != "CAPACITY") {
                fail("unsupported header: " + key);
            }
            if (!headers.emplace(key, trim(line.substr(sep + 1))).second) {
                fail("duplicate header: " + key);
            }
        } else if (stage == Stage::Coord) {
            const auto row = parse_numbers(line, "coordinate row");
            if (row.size() != 3 || row[0] < 1 || row[0] > dim ||
                row[1] < -kMaxCoord || row[1] > kMaxCoord ||
                row[2] < -kMaxCoord || row[2] > kMaxCoord) {
                fail("invalid coordinate row or value out of supported range");
            }
            if (!coords.emplace(row[0], std::make_pair(row[1], row[2])).second) {
                fail("duplicate coordinate ID");
            }
        } else if (stage == Stage::Demand) {
            const auto row = parse_numbers(line, "demand row");
            if (row.size() != 2 || row[0] < 1 || row[0] > dim ||
                row[1] < 0 || row[1] > capacity) {
                fail("invalid demand row or demand exceeds CAPACITY");
            }
            if (!demands.emplace(row[0], row[1]).second) {
                fail("duplicate demand ID");
            }
        } else {
            if (depot_terminated) {
                fail("unexpected data after depot terminator");
            }
            const auto row = parse_numbers(line, "depot row");
            if (row.size() != 1) {
                fail("expected one depot entry per row");
            }
            if (row[0] == -1) {
                depot_terminated = true;
            } else if (row[0] != 1 || !depots.empty()) {
                fail("exactly one depot with ID 1 is supported");
            } else {
                depots.push_back(row[0]);
            }
        }
    }

    if (in.bad()) {
        fail("instance input I/O error");
    }
    if ((stage != Stage::Depot && stage != Stage::Done) || !depot_terminated || depots.empty()) {
        fail("missing depot section or terminator");
    }
    if (coords.size() != static_cast<Node>(dim) || demands.size() != static_cast<Node>(dim)) {
        fail("row count does not match DIMENSION");
    }
    if (demands.at(1) != 0) {
        fail("depot must have demand 0");
    }

    Instance inst;
    inst.capacity = capacity;
    inst.nodes.reserve(static_cast<Node>(dim));
    for (Cost id = 1; id <= dim; ++id) {
        const auto [x, y] = coords.at(id);
        const Cost demand = demands.at(id);
        if (id != 1 && demand == 0) {
            fail("customer demand must be positive");
        }
        inst.nodes.push_back({x, y, demand});
    }
    return inst;
}

void Instance::prepare_distances() {
    const Node n = nodes.size();
    distances.assign(n * n, 0);
    for (Node i = 0; i < n; ++i) {
        for (Node j = i + 1; j < n; ++j) {
            const Cost d = edge_distance(nodes[i], nodes[j]);
            distances[i * n + j] = d;
            distances[j * n + i] = d;
        }
    }
}

// Validate a CVRPLib Set X .sol file (customers labeled 1..n, matching internal indices).
Solution validate(std::istream& in, const Instance& inst) {
    const Node n = inst.nodes.size();
    Solution sol;
    std::vector<bool> seen(n, false);
    std::size_t served = 0;
    bool got_cost = false;
    Cost reported = -1;

    for (std::string raw_line; std::getline(in, raw_line);) {
        const std::string line = trim(raw_line);
        if (line.empty()) {
            continue;
        }
        if (got_cost) {
            fail("unexpected content after cost");
        }

        if (line.rfind("Route #", 0) == 0) {
            const auto sep = line.find(':');
            if (sep == std::string::npos || sep < 8 ||
                parse_int(line.substr(7, sep - 7), "route number") !=
                    static_cast<Cost>(sol.routes.size() + 1)) {
                fail("expected sequential route number");
            }

            const auto ids = parse_numbers(line.substr(sep + 1), "customer ID");
            if (ids.empty()) {
                fail("empty route");
            }

            Route route;
            Cost load = 0;
            Node prev = 0;
            for (Cost id : ids) {
                if (id == 0) {
                    fail("depot must not be listed inside a route");
                }
                if (id < 0 || id >= static_cast<Cost>(n)) {
                    fail("unknown customer ID");
                }
                const Node node = static_cast<Node>(id);
                if (seen[node]) {
                    fail("duplicate customer");
                }
                seen[node] = true;
                ++served;

                const Cost demand = inst.nodes[node].demand;
                if (demand > inst.capacity - load) {
                    fail("route exceeds capacity");
                }
                load += demand;
                // Recompute directly from coordinates without relying on cached distance matrix.
                sol.cost += edge_distance(inst.nodes[prev], inst.nodes[node]);
                route.push_back(node);
                prev = node;
            }
            sol.cost += edge_distance(inst.nodes[prev], inst.nodes[0]);
            sol.routes.push_back(std::move(route));
        } else {
            std::istringstream row(line);
            std::string keyword;
            std::string token;
            std::string extra;
            if (!(row >> keyword >> token) || keyword != "Cost" || (row >> extra)) {
                fail("expected route or cost line");
            }
            reported = parse_reported_cost(token);
            got_cost = true;
        }
    }

    if (in.bad()) {
        fail("solution input I/O error");
    }
    if (!got_cost) {
        fail("missing cost line");
    }
    if (served != n - 1) {
        fail("missing customer");
    }
    if (reported != sol.cost) {
        fail("reported cost mismatch: computed " + std::to_string(sol.cost));
    }
    return sol;
}

// Write solution in CVRPLib Set X .sol format (customers labeled 1..n).
void write_solution(std::ostream& out, const Solution& sol) {
    std::size_t route_num = 0;
    for (const auto& route : sol.routes) {
        out << "Route #" << ++route_num << ':';
        for (Node node : route) {
            out << ' ' << node;
        }
        out << '\n';
    }
    out << "Cost " << sol.cost << '\n';
    if (!out) {
        fail("solution output I/O error");
    }
}

} // namespace cvrp
