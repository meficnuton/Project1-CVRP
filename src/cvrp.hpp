#pragma once

#include <cstdint>
#include <iosfwd>
#include <vector>

namespace cvrp {

using Cost = std::int64_t;
using Node = std::size_t; // 0 = depot (VRP ID 1), 1..n = customers (VRP IDs 2..n+1)
using Route = std::vector<Node>;

struct Customer {
    Cost x;
    Cost y;
    Cost demand;
};

struct Instance {
    Cost capacity{};
    std::vector<Customer> nodes;
    std::vector<Cost> distances; // row-major (n+1)x(n+1), populated on solver path

    Cost dist(Node i, Node j) const {
        return distances[i * nodes.size() + j];
    }

    void prepare_distances();
};

struct Solution {
    std::vector<Route> routes;
    Cost cost{};
};

Instance read_instance(std::istream& in);
Solution validate(std::istream& in, const Instance& inst);
void write_solution(std::ostream& out, const Solution& sol);

Solution split(const Instance& inst, const Route& tour);
Solution savings(const Instance& inst);

} // namespace cvrp
