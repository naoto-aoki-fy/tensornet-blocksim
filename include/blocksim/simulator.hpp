#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace blocksim {

using Complex = std::complex<double>;
using Matrix1 = std::array<Complex, 4>;
using Matrix2 = std::array<Complex, 16>;

enum class ErrorCode {
    invalid_argument, allocation_overflow, capacity, unsupported_shape,
    svd_failure, backend_unavailable, backend_failure
};

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const char* message) : std::runtime_error(message), code_(code) {}
    ErrorCode code() const noexcept { return code_; }
private:
    ErrorCode code_;
};

struct Options {
    unsigned qubits;
    unsigned local_qubits;
    std::size_t block_size_bytes;
    unsigned launch_blocks = 0; // Zero selects the device's SM count.
    int device = 0;
};

struct BlockDiagnostic {
    std::size_t stored_bytes;
    std::vector<unsigned> bond_ranks;
    // Absolute squared singular values discarded, indexed by physical local cut.
    std::vector<double> discarded_weight;
};
using GateReport = std::vector<BlockDiagnostic>; // Indexed by output global value.

namespace detail { class State; }

class Simulator {
public:
    // Generates |0...0> on one GPU. Throws Error on invalid options or backend failure.
    explicit Simulator(const Options& options);
    ~Simulator();
    Simulator(Simulator&&) noexcept;
    Simulator& operator=(Simulator&&) noexcept;
    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;

    static constexpr std::size_t block_alignment = 64;
    static std::size_t minimum_block_size(unsigned local_qubits);

    // Matrices are row major (output row, input column). The first target is
    // the low-order digit of the gate basis. A failed gate does not commit.
    GateReport apply(unsigned target, const Matrix1& matrix);
    GateReport apply(unsigned first, unsigned second, const Matrix2& matrix);

    Complex amplitude(std::uint64_t logical_index) const;
    std::vector<unsigned> logical_to_physical() const;
    std::uint64_t block_count() const noexcept;
    std::size_t block_size_bytes() const noexcept;

private:
    std::unique_ptr<detail::State> state_;
};

} // namespace blocksim
