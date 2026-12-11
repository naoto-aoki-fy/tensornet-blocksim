#pragma once

#include "blocksim/simulator.hpp"

#include <limits>
#include <type_traits>

#ifdef __CUDACC__
#define BS_HD __host__ __device__
#else
#define BS_HD
#endif

namespace blocksim::detail {

constexpr unsigned max_sites = 63;
constexpr unsigned side = 32;
constexpr std::size_t alignment = Simulator::block_alignment;

struct C {
    double re, im;
    BS_HD C operator+(C b) const { return {re + b.re, im + b.im}; }
    BS_HD C operator*(C b) const { return {re*b.re - im*b.im, re*b.im + im*b.re}; }
    BS_HD C operator*(double b) const { return {re*b, im*b}; }
    BS_HD C& operator+=(C b) { return *this = *this + b; }
};
static_assert(sizeof(C) == 16);
BS_HD inline double square(C x) { return x.re*x.re + x.im*x.im; }

struct Header { std::uint64_t used; unsigned sites, zero; };
struct Site { std::uint64_t offset; unsigned left, right; };
static_assert(sizeof(Header) == 16 && sizeof(Site) == 16);

template <class T>
BS_HD T read(const unsigned char* p) {
    static_assert(std::is_trivially_copyable_v<T>);
    T value;
    auto* dst = reinterpret_cast<unsigned char*>(&value);
    for (std::size_t i = 0; i < sizeof(T); ++i) dst[i] = p[i];
    return value;
}

template <class T>
BS_HD void write(unsigned char* p, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* src = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t i = 0; i < sizeof(T); ++i) p[i] = src[i];
}

BS_HD inline std::size_t aligned(std::size_t n) {
    return (n + alignment - 1) & ~(alignment - 1);
}
BS_HD inline std::size_t site_data_begin(unsigned sites) {
    return aligned(sizeof(Header) + sites*sizeof(Site));
}
BS_HD inline std::size_t entries(unsigned l, unsigned r) { return 2u*l*r; }
BS_HD inline std::size_t stored_bytes(unsigned sites, const unsigned* ranks) {
    std::size_t bytes = site_data_begin(sites);
    for (unsigned i = 0; i < sites; ++i)
        bytes += aligned(entries(ranks[i], ranks[i + 1])*sizeof(C));
    return bytes;
}
BS_HD inline const unsigned char* slot(const unsigned char* base, std::size_t stride,
                                        std::uint64_t g) { return base + g*stride; }
BS_HD inline unsigned char* slot(unsigned char* base, std::size_t stride,
                                  std::uint64_t g) { return base + g*stride; }

BS_HD inline Site site(const unsigned char* p, unsigned i) {
    return read<Site>(p + sizeof(Header) + i*sizeof(Site));
}
BS_HD inline void product_zero_state(unsigned char* p, unsigned locals, bool zero) {
    std::size_t offset = site_data_begin(locals);
    for (unsigned i = 0; i < locals; ++i) {
        write(p + sizeof(Header) + i*sizeof(Site), Site{offset, 1, 1});
        write(p + offset, C{!zero || i != 0 ? 1.0 : 0.0, 0});
        write(p + offset + sizeof(C), C{0, 0});
        offset += aligned(2*sizeof(C));
    }
    write(p, Header{offset, locals, zero ? 1u : 0u});
}

struct Layout {
    unsigned qubits, locals;
    std::uint64_t blocks;
    std::size_t stride, array_bytes;
};
inline std::size_t minimum_size(unsigned locals) {
    if (locals > max_sites) throw Error(ErrorCode::invalid_argument, "too many local qubits");
    return site_data_begin(locals) + locals*aligned(2*sizeof(C));
}
inline Layout make_layout(const Options& o) {
    if (o.qubits > max_sites || o.local_qubits > o.qubits || o.device < 0)
        throw Error(ErrorCode::invalid_argument, "require 0 <= L <= N <= 63 and a nonnegative device");
    if (o.block_size_bytes % alignment != 0)
        throw Error(ErrorCode::invalid_argument, "block capacity must be 64-byte aligned");
    if (o.block_size_bytes < minimum_size(o.local_qubits))
        throw Error(ErrorCode::capacity, "block capacity cannot hold rank-one MPS");
    const std::uint64_t blocks = std::uint64_t{1} << (o.qubits - o.local_qubits);
    if (blocks > (std::numeric_limits<std::size_t>::max() / 2) / o.block_size_bytes)
        throw Error(ErrorCode::allocation_overflow, "two fixed-slot arrays overflow size_t");
    return {o.qubits, o.local_qubits, blocks, o.block_size_bytes,
            static_cast<std::size_t>(blocks)*o.block_size_bytes};
}

// The valid block count is bounded by allocation size, so adding an unsigned
// CUDA grid stride to a valid index cannot wrap.
BS_HD inline std::uint64_t advance(std::uint64_t g, unsigned blocks) { return g + blocks; }

struct RawReport {
    std::size_t bytes;
    unsigned ranks[max_sites];
    double discarded[max_sites];
};

enum class WorkError : int { ok, shape, svd, capacity };

} // namespace blocksim::detail
