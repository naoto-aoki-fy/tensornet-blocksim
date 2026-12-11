#pragma once

#include "layout.hpp"
#include <algorithm>
#include <array>

namespace blocksim::detail {

using Placement = std::array<unsigned, max_sites>; // Logical index -> physical position.

BS_HD inline unsigned bit(std::uint64_t value, unsigned pos) {
    return static_cast<unsigned>((value >> pos) & 1u);
}
BS_HD inline std::uint64_t put_bit(std::uint64_t value, unsigned pos, unsigned b) {
    const auto mask = std::uint64_t{1} << pos;
    return (value & ~mask) | (b ? mask : 0);
}

struct Plan {
    unsigned locals, arity, exchanges;
    unsigned targets[2];      // Post-exchange physical positions, gate argument order.
    unsigned displaced[2];    // Old local positions, descending.
    unsigned incorporated[2]; // Old global positions, relative to the first global bit.
    C matrix[16];

    BS_HD std::uint64_t input(std::uint64_t output, unsigned t) const {
        for (unsigned j = 0; j < exchanges; ++j)
            output = put_bit(output, incorporated[j], bit(t, j));
        return output;
    }
    BS_HD unsigned fixed(std::uint64_t output, unsigned j) const {
        return bit(output, incorporated[j]);
    }
};

inline Placement identity(unsigned n) {
    Placement p{};
    for (unsigned i = 0; i < n; ++i) p[i] = i;
    return p;
}

inline std::uint64_t physical_index(std::uint64_t logical, const Placement& p, unsigned n) {
    std::uint64_t physical = 0;
    for (unsigned i = 0; i < n; ++i) physical = put_bit(physical, p[i], bit(logical, i));
    return physical;
}

inline Plan make_plan(const Layout& layout, const Placement& before, Placement& after,
                      const unsigned* targets, unsigned arity, const Complex* matrix) {
    if (arity == 0 || arity > 2 || arity > layout.locals)
        throw Error(ErrorCode::invalid_argument, "number of gate targets exceeds the local slots");
    for (unsigned i = 0; i < arity; ++i)
        if (targets[i] >= layout.qubits || (i && targets[0] == targets[i]))
            throw Error(ErrorCode::invalid_argument, "invalid or repeated gate target");
    Plan plan{};
    plan.arity = arity;
    plan.locals = layout.locals;
    unsigned incoming[2]{};
    for (unsigned i = 0; i < arity; ++i)
        if (before[targets[i]] >= layout.locals) incoming[plan.exchanges++] = targets[i];
    if (plan.exchanges == 2 && before[incoming[0]] < before[incoming[1]])
        std::swap(incoming[0], incoming[1]);
    after = before;
    unsigned displaced = 0;
    for (unsigned pos = layout.locals; pos > 0 && displaced < plan.exchanges;) {
        --pos;
        bool targeted = false;
        for (unsigned i = 0; i < arity; ++i) targeted |= before[targets[i]] == pos;
        if (targeted) continue;
        const auto it = std::find(before.begin(), before.begin() + layout.qubits, pos);
        const unsigned j = displaced++;
        plan.displaced[j] = pos;
        plan.incorporated[j] = before[incoming[j]] - layout.locals;
        std::swap(after[it - before.begin()], after[incoming[j]]);
    }
    for (unsigned i = 0; i < arity; ++i) plan.targets[i] = after[targets[i]];
    const auto dim = 1u << arity;
    for (unsigned i = 0; i < dim*dim; ++i) {
        if (!std::isfinite(matrix[i].real()) || !std::isfinite(matrix[i].imag()))
            throw Error(ErrorCode::invalid_argument, "gate entries must be finite");
        plan.matrix[i] = {matrix[i].real(), matrix[i].imag()};
    }
    // The caller supplies a unitary. A tolerance allows ordinary double rounding.
    for (unsigned i = 0; i < dim; ++i)
        for (unsigned j = 0; j < dim; ++j) {
            Complex inner{};
            for (unsigned k = 0; k < dim; ++k)
                inner += std::conj(matrix[k*dim + i])*matrix[k*dim + j];
            if (!(std::abs(inner - (i == j ? 1.0 : 0.0)) <= 1e-12))
                throw Error(ErrorCode::invalid_argument, "gate matrix is not unitary");
        }
    return plan;
}

} // namespace blocksim::detail
