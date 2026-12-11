#include "circuits.hpp"
#include "mps.hpp"
#include "state.hpp"

#include <numeric>
#include <random>

namespace {
using namespace test;
using namespace blocksim::detail;

// A dependency-free, test-only one-sided Jacobi SVD, independent of cuSolverDx.
struct CpuExec {
    bool lead() const { return true; }
    unsigned lane() const { return 0; }
    unsigned width() const { return 1; }
    void sync() const {}

    WorkError svd(Workspace& w, unsigned m, unsigned n) const {
        const bool transpose = m < n;
        const auto rows = std::max(m,n), cols = std::min(m,n);
        Complex a[side*side]{}, v[side*side]{};
        const auto into = [](Complex z) { return C{z.real(), z.imag()}; };
        for (unsigned i = 0; i < rows; ++i)
            for (unsigned j = 0; j < cols; ++j) {
                const auto x = transpose ? w.matrix[j*n+i] : w.matrix[i*n+j];
                a[i*cols+j] = Complex{x.re, transpose ? -x.im : x.im};
            }
        for (unsigned i = 0; i < cols; ++i) v[i*cols+i] = 1;
        unsigned step = 0;
        for (; step < 80; ++step) {
            bool rotated = false;
            for (unsigned p = 0; p < cols; ++p)
                for (unsigned q = p+1; q < cols; ++q) {
                    double alpha = 0, beta = 0;
                    Complex gamma{};
                    for (unsigned r = 0; r < rows; ++r) {
                        auto* x = a + r*cols;
                        alpha += std::norm(x[p]);
                        beta += std::norm(x[q]);
                        gamma += std::conj(x[p])*x[q];
                    }
                    const double mag = std::abs(gamma);
                    if (mag <= 2e-15*std::sqrt(alpha)*std::sqrt(beta) || mag <= 1e-30*(alpha+beta))
                        continue;
                    const double tau = (beta-alpha)/(2*mag);
                    const double t = std::copysign(1.0, tau)/(std::abs(tau)+std::hypot(1.0,tau));
                    const double cs = 1/std::hypot(1.0,t);
                    const Complex s = (t*cs/mag)*gamma;
                    const auto update = [&](Complex* x) {
                        const auto old = x[p];
                        x[p] = cs*old - std::conj(s)*x[q];
                        x[q] = s*old + cs*x[q];
                    };
                    for (unsigned r = 0; r < rows; ++r) update(a+r*cols);
                    for (unsigned r = 0; r < cols; ++r) update(v+r*cols);
                    rotated = true;
                }
            if (!rotated) break;
        }
        if (step == 80) return WorkError::svd;
        double values[side]{};
        unsigned order[side];
        std::iota(order, order+cols, 0u);
        for (unsigned j = 0; j < cols; ++j)
            for (unsigned i = 0; i < rows; ++i) values[j] = std::hypot(values[j], std::abs(a[i*cols+j]));
        std::sort(order, order+cols, [&](unsigned i, unsigned j) { return values[i] > values[j]; });
        for (unsigned j = 0; j < cols; ++j) {
            const unsigned k = order[j];
            const double s = values[k] > values[order[0]]*4e-15 ? values[k] : 0;
            w.singular[j] = s;
            for (unsigned i = 0; i < rows; ++i) {
                const auto u = s ? a[i*cols+k]/s : Complex{i == j ? 1.0 : 0.0};
                if (transpose) w.vh[j*n+i] = into(std::conj(u));
                else w.u[i*cols+j] = into(u);
            }
            for (unsigned i = 0; i < cols; ++i) {
                if (transpose) w.u[i*cols+j] = into(v[i*cols+k]);
                else w.vh[j*n+i] = into(std::conj(v[i*cols+k]));
            }
        }
        return WorkError::ok;
    }
};

class TestBackend : public Backend {
public:
    TestBackend(Layout layout, unsigned grid) : l(layout), workers(grid ? grid : 3) {
        for (auto& store : slots) store.resize(l.array_bytes, 0xA5);
        for (std::uint64_t g = 0; g < l.blocks; ++g)
            product_zero_state(slot(slots[0].data(), l.stride, g), l.locals, g != 0);
    }

    std::vector<RawReport> evaluate(const Plan& plan) override {
        CpuExec exec;
        auto input = slots[active].data(), output = slots[1-active].data();
        const auto arena = arena_elements(l);
        std::vector<C> data(arena*3);
        auto w = std::make_unique<Workspace>();
        for (unsigned i = 0; i < 3; ++i) w->chains[i].data = data.data() + i*arena;
        std::vector<RawReport> report(l.blocks);
        std::vector<unsigned> hits(l.blocks);
        for (unsigned b = 0; b < workers; ++b)
            for (std::uint64_t g = b; g < l.blocks; g = advance(g, workers)) {
                ++hits[g];
                auto* p = slot(output, l.stride, g);
                const std::vector<unsigned char> before(p, p+l.stride);
                const auto err = run_output(exec, *w, plan, input, p, l.stride, g, report[g]);
                if (err != WorkError::ok) work_failed(err);
                require(report[g].bytes <= l.stride, "slot exceeds capacity");
                require(std::equal(p+report[g].bytes, p+l.stride, before.data()+report[g].bytes),
                        "unused tail was touched");
                if (fail) work_failed(WorkError::svd); // One output already written.
            }
        for (auto hit : hits) require(hit == 1, "grid stride did not visit output exactly once");
        return report;
    }

    void commit() noexcept override { active = 1-active; }
    std::vector<unsigned char> read_slot(std::uint64_t g) const override {
        const auto* p = slot(slots[active].data(), l.stride, g);
        return {p, p + read<Header>(p).used};
    }
    bool fail = false;

private:
    Layout l;
    unsigned workers, active = 0;
    std::vector<unsigned char> slots[2];
};

State make(const Options& opt) {
    const auto l = make_layout(opt);
    return State(l, std::make_unique<TestBackend>(l, opt.launch_blocks));
}

void layout_and_exchange() {
    const auto min = Simulator::minimum_block_size(4);
    require(min == 384, "rank-one padded size");
    const auto l = make_layout({7,4,min+64});
    const auto base = identity(7);
    Placement after{};
    const unsigned targets[]{4,6};
    const auto plan = make_plan(l, base, after, targets, 2, cnot().data());
    require(plan.exchanges == 2 && plan.displaced[0] == 3 && plan.displaced[1] == 2 &&
            plan.incorporated[0] == 2 && plan.incorporated[1] == 0 &&
            plan.targets[0] == 2 && plan.targets[1] == 3, "exchange order");
    for (std::uint64_t g = 0; g < l.blocks; ++g)
        for (unsigned t = 0; t < 4; ++t)
            for (unsigned local = 0; local < 16; ++local) {
                const auto old_local = (local & 3u) | (8*plan.fixed(g,0)) | (4*plan.fixed(g,1));
                const auto logical = (plan.input(g,t)<<4) | old_local;
                const auto expected = (g << 4) | (local & 3u) | (8*bit(t,0)) | (4*bit(t,1));
                require(physical_index(logical, after, 7) == expected, "gather/project equivalence");
            }

    alignas(alignment) unsigned char array[8*448]{};
    require(reinterpret_cast<std::uintptr_t>(array) % alignment == 0, "base alignment");
    for (std::uint64_t g = 0; g < 8; ++g) {
        auto* p = slot(array, l.stride, g);
        require(p-array == static_cast<std::ptrdiff_t>(g*l.stride), "incorrect address spacing");
        product_zero_state(p, l.locals, g != 0);
        require(read<Header>(p).used == min, "incorrect stored bytes");
        for (unsigned i = 0; i < 4; ++i)
            require(site(p,i).offset % alignment == 0, "tensor alignment");
    }
    must_throw(ErrorCode::invalid_argument, [] { make_layout({4,5,512}); });
    must_throw(ErrorCode::invalid_argument, [&] { make_layout({4,4,min+1}); });
    must_throw(ErrorCode::capacity, [&] { make_layout({4,4,min-64}); });
    must_throw(ErrorCode::allocation_overflow, [] { make_layout({63,0,64}); });

    auto vacuum = make({0,0,64});
    require(vacuum.amplitude(0) == Complex{1}, "vacuum amplitude");
    auto all_global = make({2,0,64});
    require(all_global.amplitude(0) == Complex{1} && all_global.amplitude(1) == Complex{},
            "zero-local multi-slot state");
    auto single = make({2,1,128});
    must_throw(ErrorCode::invalid_argument, [&] { single.apply(0, 1, cnot()); });
    Dense d(2);
    single.apply(1, h());
    d.apply({1}, h());
    compare(single, d);
}

void many_exchanges() {
    std::mt19937 rng(2707);
    for (unsigned locals : {2u, 3u, 4u, 5u}) {
        auto s = make({7,locals,4096,3});
        Dense d(7);
        for (unsigned step = 0; step < 48; ++step) {
            const unsigned a = rng()%7;
            if (step % 3 == 0) {
                const auto rotation = phase((rng()%32)*0.23);
                s.apply(a, rotation);
                d.apply({a}, rotation);
            } else {
                const unsigned b = (a + 1 + rng()%6)%7;
                const auto mat = step % 3 == 1 ? fourier() : cnot();
                s.apply(a, b, mat);
                d.apply({a,b}, mat);
            }
            compare(s, d);
        }
    }
}

void candidate_ties() {
    require(better({3,0.1,2}, {0,0.2,1}), "candidate must prioritize minimax");
    require(better({3,0.1,1}, {0,0.1,2}), "candidate must prioritize loss per byte over site order");
    require(better({0,0.1,1}, {3,0.1,1}), "equal scores must prefer lowest site");
    const unsigned before[]{1,3,1}, after[]{1,2,1};
    require(stored_bytes(2,before) > stored_bytes(2,after), "rank loss should cross padding boundary");
    const unsigned lower[]{1,1,1};
    require(stored_bytes(2,after) == stored_bytes(2,lower), "rank loss can save zero padded bytes");
}

void successive_reductions() {
    const auto l = make_layout({6,6,4096});
    auto backend = std::make_unique<TestBackend>(l, 1);
    auto* inspect = backend.get();
    State s(l, std::move(backend));
    for (unsigned i = 0; i < 3; ++i) s.apply(i, i+3, cat(0.18+0.11*i));
    auto w = std::make_unique<Workspace>();
    std::vector<C> data(arena_elements(l));
    Chain& c = w->chains[0];
    c.data = data.data();
    const auto input = inspect->read_slot(0);
    load(c, input.data(), 6);

    const auto capacity = Simulator::minimum_block_size(6);
    require(stored_bytes(c.count, c.rank) > 2*capacity, "not a multi-reduction input");
    std::vector<unsigned char> out(capacity);
    CpuExec exec;
    RawReport report{};
    const auto err = compress(exec, *w, c, capacity, out.data(), report);
    require(err == WorkError::ok && report.bytes == capacity, "successive reductions did not fit");
    unsigned charged_cuts = 0;
    double loss = 0;
    for (double weight : report.discarded) {
        charged_cuts += weight > 0;
        loss += weight;
    }
    require(charged_cuts >= 2, "successive reductions did not distribute their loss");
    double norm = 0;
    for (unsigned x = 0; x < 64; ++x) {
        C amp[side]{{1,0}};
        for (unsigned i = 0; i < 6; ++i) {
            C next[side]{};
            for (unsigned b = 0; b < c.rank[i+1]; ++b)
                for (unsigned a = 0; a < c.rank[i]; ++a)
                    next[b] += amp[a]*c.data[c.offset[i] + (2*a+bit(x,i))*c.rank[i+1]+b];
            std::copy_n(next, c.rank[i+1], amp);
        }
        norm += square(amp[0]);
    }
    require(std::abs(norm + loss - 1) < 1e-11, "successive discarded weights do not account for norm loss");
}

void failed_gate_is_atomic() {
    const auto l = make_layout({4,2,512});
    auto backend = std::make_unique<TestBackend>(l, 3);
    auto* injected = backend.get();
    State s(l, std::move(backend));
    Dense d(4);
    s.apply(3, h());
    d.apply({3}, h());
    const auto before = snapshot(s, 4);
    const auto placement = s.logical_to_physical();
    injected->fail = true;
    must_throw(ErrorCode::svd_failure, [&] { s.apply(2, 0, fourier()); });
    require(before == snapshot(s, 4) && placement == s.logical_to_physical(),
            "failure changed committed state");
    injected->fail = false;
    s.apply(2, 0, fourier());
    d.apply({2,0}, fourier());
    compare(s, d);
}
} // namespace

int main() {
    try {
        layout_and_exchange();
        for (unsigned grid : {1u, 3u, 12u}) {
            auto s = make({7,4,4096,grid});
            verify_exact(s, 4096);
        }
        many_exchanges();
        candidate_ties();
        compression_cases(make);
        successive_reductions();
        failed_gate_is_atomic();
        auto limits = make({12,12,1u<<20,1});
        verify_shape_limit(limits);
        std::cout << "CPU layout, MPS, compression and transaction checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
