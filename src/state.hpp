#pragma once

#include "placement.hpp"

namespace blocksim::detail {

class Backend {
public:
    virtual ~Backend() = default;
    virtual std::vector<RawReport> evaluate(const Plan& plan) = 0;
    virtual void commit() noexcept = 0;
    virtual std::vector<unsigned char> read_slot(std::uint64_t g) const = 0;
};

std::unique_ptr<Backend> make_backend(const Layout&, const Options&);
[[noreturn]] void work_failed(WorkError);

class State {
public:
    State(Layout layout, std::unique_ptr<Backend> backend)
        : layout_(layout), placement_(identity(layout.qubits)), backend_(std::move(backend)) {}

    GateReport apply(const unsigned* targets, unsigned arity, const Complex* matrix);
    GateReport apply(unsigned target, const Matrix1& m) { return apply(&target, 1, m.data()); }
    GateReport apply(unsigned first, unsigned second, const Matrix2& m) {
        const unsigned targets[]{first, second};
        return apply(targets, 2, m.data());
    }

    Complex amplitude(std::uint64_t index) const;
    std::vector<unsigned> logical_to_physical() const {
        return {placement_.begin(), placement_.begin() + layout_.qubits};
    }
    const Layout& layout() const noexcept { return layout_; }

private:
    Layout layout_;
    Placement placement_;
    std::unique_ptr<Backend> backend_;
};
} // namespace blocksim::detail
