#pragma once

#include "blocksim/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

namespace test {
using namespace blocksim;

inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class F>
void must_throw(ErrorCode code, F action) {
    try {
        action();
    } catch (const Error& e) {
        require(e.code() == code, e.what());
        return;
    }
    throw std::runtime_error("expected blocksim::Error");
}

class Dense {
public:
    explicit Dense(unsigned n) : amplitudes(std::size_t{1} << n) { amplitudes[0] = 1; }
    std::vector<Complex> amplitudes;

    template<std::size_t Len>
    void apply(const std::vector<unsigned>& targets, const std::array<Complex, Len>& gate) {
        auto old = amplitudes;
        const auto dim = std::size_t{1} << targets.size();
        for (std::size_t dst = 0; dst < amplitudes.size(); ++dst) {
            std::size_t base = dst, row = 0;
            for (unsigned i = 0; i < targets.size(); ++i) {
                const auto mask = std::size_t{1} << targets[i];
                if (dst & mask) row |= std::size_t{1} << i;
                base &= ~mask;
            }
            amplitudes[dst] = 0;
            for (std::size_t col = 0; col < dim; ++col) {
                auto src = base;
                for (unsigned i = 0; i < targets.size(); ++i)
                    if (col & (std::size_t{1} << i)) src |= std::size_t{1} << targets[i];
                amplitudes[dst] += gate[row*dim+col]*old[src];
            }
        }
    }
};

template<class S>
std::vector<Complex> snapshot(const S& s, unsigned n) {
    std::vector<Complex> result(std::size_t{1} << n);
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = s.amplitude(i);
    return result;
}

template<class S>
void compare(const S& state, const Dense& reference) {
    double max = 0;
    for (std::size_t i = 0; i < reference.amplitudes.size(); ++i) {
        const double d = std::abs(state.amplitude(i) - reference.amplitudes[i]);
        require(std::isfinite(d), "nonfinite amplitude");
        max = std::max(max, d);
    }
    require(max <= 1e-11, "maximum amplitude difference = " + std::to_string(max));
}

inline Matrix1 h() {
    const auto d = std::sqrt(0.5);
    return {d, d, d, -d};
}
inline Matrix1 phase(double angle) { return {1, 0, 0, std::polar(1.0, angle)}; }
inline Matrix2 cnot() {
    Matrix2 m{};
    for (unsigned i = 0; i < 4; ++i) m[(i ^ ((i & 1u) ? 2u : 0u))*4+i] = 1;
    return m;
}
inline Matrix2 fourier() {
    const Complex powers[]{1, {0, 1}, -1, {0, -1}};
    Matrix2 m;
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 4; ++c) m[r*4+c] = powers[(r*c)%4]*0.5;
    return m;
}
inline Matrix2 cat(double p) {
    Matrix2 m{};
    m[0] = m[15] = std::sqrt(1-p);
    m[12] = std::sqrt(p);
    m[3] = -std::sqrt(p);
    m[5] = m[10] = 1;
    return m;
}

template<class S>
void verify_exact(S& s, std::size_t capacity) {
    Dense d(7);
    compare(s, d);
    auto one = [&](unsigned i, const Matrix1& mat) {
        const auto report = s.apply(i, mat);
        require(report.size() == 8, "wrong number of output slots");
        for (const auto& block : report)
            for (double loss : block.discarded_weight) require(loss == 0, "unexpected truncation");
        d.apply({i}, mat);
        compare(s, d);
    };
    auto two = [&](unsigned i, unsigned j, const Matrix2& mat) {
        const auto report = s.apply(i, j, mat);
        for (const auto& block : report) {
            require(block.stored_bytes <= capacity, "over-capacity slot");
            for (double loss : block.discarded_weight) require(loss == 0, "unexpected truncation");
        }
        d.apply({i,j}, mat);
        compare(s, d);
    };

    one(0, h());
    two(3, 0, fourier()); // Reversed non-adjacent local targets.
    two(0, 2, cnot());
    one(2, phase(1.7));
    two(6, 3, cnot()); // One global target; local site 3 is protected.
    require(s.logical_to_physical() == std::vector<unsigned>({0,1,6,3,4,5,2}),
            "one-global logical placement");
    one(6, phase(-0.4));
    two(5, 4, fourier()); // Two global targets.
    require(s.logical_to_physical() == std::vector<unsigned>({0,1,6,5,2,3,4}),
            "two-global logical placement");
    two(2, 6, cnot()); // Two globals again, with nontrivial input blocks.
    one(0, h());
    one(0, phase(0.9));
    two(4, 3, cnot());
    one(5, phase(-0.7));

    const auto before = snapshot(s, 7);
    const auto placement = s.logical_to_physical();
    must_throw(ErrorCode::invalid_argument, [&] { s.apply(2, 2, fourier()); });
    must_throw(ErrorCode::invalid_argument, [&] { s.apply(0, Matrix1{}); });
    must_throw(ErrorCode::invalid_argument, [&] { s.apply(7, h()); });
    must_throw(ErrorCode::invalid_argument, [&] { (void)s.amplitude(128); });
    require(placement == s.logical_to_physical() && before == snapshot(s, 7),
            "invalid gate changed state or placement");
}

inline std::array<Complex, 4> marginal(const std::vector<Complex>& state, unsigned bit) {
    std::array<Complex, 4> result{};
    const auto mask = std::size_t{1} << bit;
    for (std::size_t i = 0; i < state.size(); ++i) {
        if (i & mask) continue;
        const Complex x[]{state[i], state[i | mask]};
        for (unsigned r = 0; r < 2; ++r)
            for (unsigned c = 0; c < 2; ++c) result[r*2+c] += x[r]*std::conj(x[c]);
    }
    return result;
}

template<class S>
unsigned verify_compression(S& s, double p, double q, std::size_t capacity) {
    // (1-p)(1-q)|000> + (1-p)q|011> + p|110>, in probabilities.
    Dense exact(3);
    const auto first = cat(p);
    const auto second = cat(q);
    s.apply(1, 2, first);
    exact.apply({1, 2}, first);
    compare(s, exact);
    const auto report = s.apply(0, 1, second);
    exact.apply({0, 1}, second);
    require(report.size() == 1, "wrong report size");
    const auto& block = report[0];
    require(block.stored_bytes == capacity, "incorrect compressed slot size");
    const auto& cut = block.discarded_weight;
    const unsigned truncated = cut[0] > cut[1] ? 0 : 1;
    require(block.bond_ranks[truncated] == 1 && block.bond_ranks[1-truncated] == 2,
            "incorrect rank allocation after compression");
    require(std::abs(cut[truncated] - std::min(p, (1-p)*q)) < 1e-11 &&
            cut[1-truncated] == 0, "incorrect discarded weight");
    const auto actual = snapshot(s, 3);
    double loss = 0;
    double norm = 0;
    for (unsigned i = 0; i < actual.size(); ++i) {
        loss += std::norm(exact.amplitudes[i] - actual[i]);
        norm += std::norm(actual[i]);
    }
    require(std::abs(loss - cut[truncated]) < 1e-11 &&
            std::abs(norm + loss - 1) < 1e-11, "compression renormalized or lost the wrong weight");

    // Compare the error of every (not renormalized) reduced density matrix.
    // For the symmetric case, the exact endpoint marginals agree.
    if (std::abs(p - (1-p)*q) < 1e-14)
        require(std::abs(marginal(exact.amplitudes, 0)[3] - marginal(exact.amplitudes, 2)[3]) < 1e-13,
                "input is not symmetric in the endpoints");
    for (unsigned bit = 0; bit < 3; ++bit) {
        const auto want = marginal(exact.amplitudes, bit);
        const auto got = marginal(actual, bit);
        double frobenius2 = 0;
        for (unsigned j = 0; j < 4; ++j) frobenius2 += std::norm(want[j]-got[j]);
        require(std::abs(std::sqrt(frobenius2)-loss) < 1e-11, "unexpected one-bit marginal error");
        const bool lost_one = truncated == 0 ? bit != 2 : bit != 0;
        require(std::abs(want[lost_one ? 3 : 0]-got[lost_one ? 3 : 0]-loss) < 1e-11,
                "incorrect bit-resolved marginal bias");
    }
    return truncated;
}

template<class S>
void verify_shape_limit(S& limits) {
    // Six across-center Bell pairs need rank 64. The 32-dimension solver
    // must fail before a successful application would produce this state.
    bool failed = false;
    for (unsigned q = 0; q < 6; ++q) {
        limits.apply(q, h());
        const auto before = snapshot(limits, 12);
        const auto placement = limits.logical_to_physical();
        try {
            limits.apply(q, q+6, cnot());
        } catch (const Error& e) {
            require(e.code() == ErrorCode::unsupported_shape, e.what());
            require(before == snapshot(limits, 12) && placement == limits.logical_to_physical(),
                    "unsupported shape modified the previous state");
            failed = true;
            break;
        }
    }
    require(failed, "expected unsupported shape");
}

template<class S>
void verify_permutation_symmetric_input(S& s, std::size_t capacity) {
    Dense exact(3);
    const auto prepare = cat(0.2);
    s.apply(0, 1, prepare);
    exact.apply({0,1}, prepare);
    const auto report = s.apply(0, 2, cnot());
    exact.apply({0,2}, cnot());
    const auto actual = snapshot(s, 3);
    const auto& block = report.at(0);
    require(block.stored_bytes <= capacity, "symmetric state exceeds the byte budget");
    require(std::abs(block.discarded_weight[0]+block.discarded_weight[1]-0.2) < 1e-11,
            "incorrect symmetric state loss");
    for (unsigned bit = 0; bit < 3; ++bit) {
        const auto want = marginal(exact.amplitudes, bit);
        const auto got = marginal(actual, bit);
        for (unsigned i = 0; i < 4; ++i)
            require(std::abs((want[i] - got[i]) - Complex{i == 3 ? 0.2 : 0.0}) < 1e-11,
                    "permutation-symmetric input has incorrect one-bit error");
    }
}

template<class Make>
void compression_cases(Make make) {
    const auto capacity = Simulator::minimum_block_size(3);
    auto a = make(Options{3,3,capacity,1});
    auto b = make(Options{3,3,capacity,3});
    auto symmetric = make(Options{3,3,capacity});
    auto ghz = make(Options{3,3,capacity});
    require(verify_compression(a, 0.2, 0.07, capacity) == 0, "expected first cut");
    require(verify_compression(b, 0.04, 0.25, capacity) == 1, "expected second cut");
    (void)verify_compression(symmetric, 0.2, 0.25, capacity);
    verify_permutation_symmetric_input(ghz, capacity);
}

} // namespace test
