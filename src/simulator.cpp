#include "state.hpp"

namespace blocksim::detail {

[[noreturn]] void work_failed(WorkError e) {
    switch (e) {
    case WorkError::shape:
        throw Error(ErrorCode::unsupported_shape, "intermediate MPS exceeds the supported SVD shape or bond rank (32)");
    case WorkError::svd:
        throw Error(ErrorCode::svd_failure, "MPS SVD did not converge or returned invalid singular values");
    case WorkError::capacity:
        throw Error(ErrorCode::capacity, "MPS could not be compressed to the slot capacity");
    case WorkError::ok:
        break;
    }
    throw Error(ErrorCode::backend_failure, "unexpected backend status");
}

GateReport State::apply(const unsigned* targets, unsigned arity, const Complex* matrix) {
    Placement after{};
    const auto plan = make_plan(layout_, placement_, after, targets, arity, matrix);
    auto raw = backend_->evaluate(plan);
    GateReport report;
    report.reserve(raw.size());
    const auto cuts = layout_.locals ? layout_.locals - 1 : 0;
    for (const auto& r : raw)
        report.push_back({r.bytes, {r.ranks, r.ranks + cuts}, {r.discarded, r.discarded + cuts}});
    // No throwing operations after the commit point.
    backend_->commit();
    placement_ = after;
    return report;
}

Complex State::amplitude(std::uint64_t index) const {
    if (index >= (std::uint64_t{1} << layout_.qubits))
        throw Error(ErrorCode::invalid_argument, "logical basis index is out of range");
    const auto physical = physical_index(index, placement_, layout_.qubits);
    const auto p = backend_->read_slot(physical >> layout_.locals);
    if (read<Header>(p.data()).zero) return {};
    C previous[side]{{1, 0}}, next[side]{};
    for (unsigned i = 0; i < layout_.locals; ++i) {
        const auto s = site(p.data(), i);
        const auto digit = bit(physical, i);
        for (unsigned j = 0; j < s.right; ++j) {
            C x{};
            for (unsigned k = 0; k < s.left; ++k)
                x += previous[k]*read<C>(p.data() + s.offset + ((2*k+digit)*s.right+j)*sizeof(C));
            next[j] = x;
        }
        for (unsigned j = 0; j < s.right; ++j) previous[j] = next[j];
    }
    return {previous[0].re, previous[0].im};
}

} // namespace blocksim::detail

namespace blocksim {

Simulator::Simulator(const Options& options) {
    const auto layout = detail::make_layout(options);
    state_ = std::make_unique<detail::State>(layout, detail::make_backend(layout, options));
}
Simulator::~Simulator() = default;
Simulator::Simulator(Simulator&&) noexcept = default;
Simulator& Simulator::operator=(Simulator&&) noexcept = default;

std::size_t Simulator::minimum_block_size(unsigned locals) { return detail::minimum_size(locals); }
GateReport Simulator::apply(unsigned target, const Matrix1& matrix) { return state_->apply(target, matrix); }
GateReport Simulator::apply(unsigned first, unsigned second, const Matrix2& matrix) {
    return state_->apply(first, second, matrix);
}
Complex Simulator::amplitude(std::uint64_t logical_index) const { return state_->amplitude(logical_index); }
std::vector<unsigned> Simulator::logical_to_physical() const { return state_->logical_to_physical(); }
std::uint64_t Simulator::block_count() const noexcept { return state_->layout().blocks; }
std::size_t Simulator::block_size_bytes() const noexcept { return state_->layout().stride; }

} // namespace blocksim
