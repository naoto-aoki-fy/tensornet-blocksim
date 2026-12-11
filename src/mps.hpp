#pragma once

#include "placement.hpp"
#include <cmath>

#ifdef __CUDACC__
#define BS_EXEC __device__
#else
#define BS_EXEC
#endif

namespace blocksim::detail {

BS_HD inline unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }

struct Chain {
    C* data;
    unsigned count;
    unsigned rank[max_sites + 1];
    std::size_t offset[max_sites + 1];
};

struct Workspace {
    Chain chains[3]; // Current coherent sum, projected term, and merge destination.
    C matrix[side*side], u[side*side], vh[side*side];
    C scratch[2*side*side];
    double singular[side];
    double tail[max_sites], weight[max_sites], relative[max_sites];
};

inline std::size_t arena_elements(const Layout& l) {
    // Stored rank r costs at least 4*r entries in its two incident tensors.
    const unsigned input_rank = static_cast<unsigned>(
        std::min<std::size_t>(side, l.stride / (4*sizeof(C))));
    const unsigned k = std::min({2u, l.qubits - l.locals, l.locals});
    const unsigned exchange_rank = smaller(side, (1u << k)*input_rank);
    const auto elements = [](unsigned sites, auto cut_bound) {
        std::size_t n = 1;
        for (unsigned i = 0; i < sites; ++i) n += entries(cut_bound(i), cut_bound(i+1));
        return n;
    };
    const auto raw_bound = [&](unsigned cut) {
        return cut && cut < l.locals + k ? exchange_rank : 1u;
    };
    const auto local_bound = [&](unsigned cut) {
        if (!cut || cut == l.locals) return 1u;
        return std::max(1u << std::min(5u, std::min(cut, l.locals-cut)),
                        k ? exchange_rank : 1u);
    };
    // Projection of an interior site can put two large legs on one tensor,
    // but all surviving legs are still bounded by the raw exchange rank.
    return std::max(elements(l.locals+k, raw_bound), elements(l.locals, local_bound));
}

BS_HD inline void offsets(Chain& c) {
    c.offset[0] = 0;
    for (unsigned i = 0; i < c.count; ++i)
        c.offset[i + 1] = c.offset[i] + entries(c.rank[i], c.rank[i + 1]);
}
BS_HD inline void copy(C* dst, const C* src, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) dst[i] = src[i];
}
BS_HD inline void move(C* dst, const C* src, std::size_t n) {
    if (dst <= src) copy(dst, src, n);
    else for (auto i = n; i > 0; --i) dst[i - 1] = src[i - 1];
}
BS_HD inline void load(Chain& c, const unsigned char* p, unsigned count) {
    c.count = count;
    c.rank[0] = 1;
    c.offset[0] = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto s = site(p, i);
        c.rank[i + 1] = s.right;
        const auto n = entries(s.left, s.right);
        c.offset[i + 1] = c.offset[i] + n;
        for (std::size_t j = 0; j < n; ++j)
            c.data[c.offset[i] + j] = read<C>(p + s.offset + j*sizeof(C));
    }
}
BS_HD inline void store(const Chain& c, unsigned char* p, RawReport& report) {
    std::size_t offset = site_data_begin(c.count);
    for (unsigned i = 0; i < c.count; ++i) {
        const auto l = c.rank[i], r = c.rank[i + 1];
        write(p + sizeof(Header) + i*sizeof(Site), Site{offset, l, r});
        const auto n = entries(l, r);
        for (std::size_t j = 0; j < n; ++j)
            write(p + offset + j*sizeof(C), c.data[c.offset[i] + j]);
        offset += aligned(n*sizeof(C));
        if (i + 1 < c.count) report.ranks[i] = r;
    }
    report.bytes = offset;
    write(p, Header{offset, c.count, 0});
}

BS_HD inline void zero_output(unsigned char* p, unsigned locals, RawReport& report) {
    product_zero_state(p, locals, true);
    report.bytes = read<Header>(p).used;
    for (unsigned i = 0; i + 1 < locals; ++i) {
        report.ranks[i] = 1;
        report.discarded[i] = 0;
    }
}

BS_HD inline void resize_pair(Chain& c, unsigned p, unsigned rank) {
    const auto end = c.offset[p + 2];
    const auto size = c.offset[c.count];
    const auto next_end = c.offset[p] + entries(c.rank[p], rank) + entries(rank, c.rank[p + 2]);
    move(c.data + next_end, c.data + end, size - end);
    c.rank[p + 1] = rank;
    offsets(c);
}

// Project and remove an old local site. The appended labels ensure that
// there is a site on its right to absorb the selected slice.
BS_HD inline void project(Chain& c, unsigned p, unsigned digit, C* temp) {
    const auto l = c.rank[p], r = c.rank[p+1], rr = c.rank[p+2];
    const auto* a = c.data + c.offset[p];
    const auto* b = c.data + c.offset[p+1];
    for (unsigned i = 0; i < l; ++i)
        for (unsigned q = 0; q < 2; ++q)
            for (unsigned j = 0; j < rr; ++j) {
                C x{};
                for (unsigned k = 0; k < r; ++k) x += a[(2*i+digit)*r+k]*b[(2*k+q)*rr+j];
                temp[(2*i+q)*rr+j] = x;
            }
    const auto end = c.offset[p+2];
    move(c.data + c.offset[p] + entries(l, rr), c.data + end, c.offset[c.count] - end);
    copy(c.data + c.offset[p], temp, entries(l, rr));
    for (unsigned i = p+1; i < c.count; ++i) c.rank[i] = c.rank[i+1];
    --c.count;
    offsets(c);
}

BS_HD inline void append(Chain& c, unsigned digit) {
    auto* p = c.data + c.offset[c.count];
    p[digit] = {1, 0};
    p[1-digit] = {};
    c.rank[++c.count] = 1;
    offsets(c);
}

// The boundary legs are shared, all interior legs are a direct sum. The label
// sites make the sum coherent without multiplying branches or normalizing them.
BS_HD inline void add(const Chain& a, const Chain& b, Chain& out) {
    out.count = a.count;
    out.rank[0] = out.rank[out.count] = 1;
    for (unsigned i = 1; i < out.count; ++i) out.rank[i] = a.rank[i] + b.rank[i];
    offsets(out);
    for (std::size_t i = 0; i < out.offset[out.count]; ++i) out.data[i] = {};
    for (unsigned term = 0; term < 2; ++term) {
        const Chain& in = term ? b : a;
        for (unsigned p = 0; p < out.count; ++p) {
            const unsigned lshift = term && p ? a.rank[p] : 0;
            const unsigned rshift = term && p + 1 < out.count ? a.rank[p + 1] : 0;
            for (unsigned i = 0; i < in.rank[p]; ++i)
                for (unsigned q = 0; q < 2; ++q)
                    for (unsigned j = 0; j < in.rank[p + 1]; ++j)
                        out.data[out.offset[p] + (2*(i+lshift)+q)*out.rank[p+1]+j+rshift] +=
                            in.data[in.offset[p] + (2*i+q)*in.rank[p+1]+j];
        }
    }
}

BS_HD inline unsigned kept_rank(const Workspace& w, unsigned keep) {
    while (keep > 1 && w.singular[keep - 1] == 0) --keep;
    return keep;
}

template<class Exec>
BS_EXEC WorkError svd(Exec& exec, Workspace& w, unsigned m, unsigned n) {
    if (m > side || n > side) return WorkError::shape;
    return exec.svd(w, m, n);
}

// Factor a center site as U * (S VH), moving the center one step right.
template<class Exec>
BS_EXEC WorkError right(Exec& exec, Workspace& w, Chain& c, unsigned p, unsigned limit = side) {
    const auto m = 2*c.rank[p], n = c.rank[p + 1], cols = 2*c.rank[p + 2];
    if (m > side || n > side) return WorkError::shape;
    if (exec.lead()) copy(w.matrix, c.data + c.offset[p], m*n);
    exec.sync();
    const auto err = svd(exec, w, m, n);
    if (err != WorkError::ok) return err;
    const auto thin = smaller(m, n);
    const auto keep = kept_rank(w, smaller(thin, limit));
    if (exec.lead()) {
        const auto* b = c.data + c.offset[p + 1];
        for (unsigned i = 0; i < keep; ++i)
            for (unsigned j = 0; j < cols; ++j) {
                C x{};
                for (unsigned k = 0; k < n; ++k) x += w.vh[i*n+k]*b[k*cols+j];
                w.scratch[i*cols+j] = x*w.singular[i];
            }
        resize_pair(c, p, keep);
        auto* a = c.data + c.offset[p];
        for (unsigned i = 0; i < m; ++i) copy(a + i*keep, w.u + i*thin, keep);
        copy(c.data + c.offset[p + 1], w.scratch, keep*cols);
    }
    exec.sync();
    return WorkError::ok;
}

// Factor a center site as (U S) * VH, moving the center one step left.
template<class Exec>
BS_EXEC WorkError left(Exec& exec, Workspace& w, Chain& c, unsigned p) {
    const auto m = c.rank[p+1], n = 2*c.rank[p+2], rows = 2*c.rank[p];
    if (m > side || n > side) return WorkError::shape;
    if (exec.lead()) copy(w.matrix, c.data + c.offset[p + 1], m*n);
    exec.sync();
    const auto err = svd(exec, w, m, n);
    if (err != WorkError::ok) return err;
    const auto thin = smaller(m, n);
    const auto keep = kept_rank(w, thin);
    if (exec.lead()) {
        const auto* a = c.data + c.offset[p];
        for (unsigned i = 0; i < rows; ++i)
            for (unsigned j = 0; j < keep; ++j) {
                C x{};
                for (unsigned k = 0; k < m; ++k) x += a[i*m+k]*w.u[k*thin+j];
                w.scratch[i*keep+j] = x*w.singular[j];
            }
        resize_pair(c, p, keep);
        copy(c.data + c.offset[p], w.scratch, rows*keep);
        copy(c.data + c.offset[p+1], w.vh, keep*n);
    }
    exec.sync();
    return WorkError::ok;
}

BS_HD inline void one(Chain& c, unsigned p, const C* mat) {
    const auto l = c.rank[p], r = c.rank[p+1];
    auto* a = c.data + c.offset[p];
    for (unsigned i = 0; i < l; ++i)
        for (unsigned j = 0; j < r; ++j) {
            const auto x = a[2*i*r+j], y = a[(2*i+1)*r+j];
            a[2*i*r+j] = mat[0]*x + mat[1]*y;
            a[(2*i+1)*r+j] = mat[2]*x + mat[3]*y;
        }
}

// Contract adjacent sites, apply either their physical SWAP or a gate in
// argument order, then factor the intermediate matrix without a byte budget.
template<class Exec>
BS_EXEC WorkError pair(Exec& exec, Workspace& w, Chain& c, unsigned p,
                    const C* gate, bool reversed = false) {
    const auto l = c.rank[p], mid = c.rank[p+1], r = c.rank[p+2];
    const auto m = 2*l, n = 2*r;
    if (m > side || n > side) return WorkError::shape;
    const auto* a = c.data + c.offset[p];
    const auto* b = c.data + c.offset[p+1];
    for (unsigned x = exec.lane(); x < l*r; x += exec.width()) {
        const auto i = x / r, j = x % r;
        C old[4]{};
        for (unsigned t = 0; t < 2; ++t)
            for (unsigned s = 0; s < 2; ++s) {
                const unsigned basis = reversed ? t + 2*s : s + 2*t;
                for (unsigned k = 0; k < mid; ++k)
                    old[basis] += a[(2*i+s)*mid+k]*b[(2*k+t)*r+j];
            }
        for (unsigned t = 0; t < 2; ++t)
            for (unsigned s = 0; s < 2; ++s) {
                const auto row = reversed ? t+2*s : s+2*t;
                C result{};
                if (gate)
                    for (unsigned col = 0; col < 4; ++col) result += gate[row*4+col]*old[col];
                else result = old[t+2*s];
                w.matrix[(2*i+s)*n+t*r+j] = result;
            }
    }
    exec.sync();
    const auto err = svd(exec, w, m, n);
    if (err != WorkError::ok) return err;
    const auto thin = smaller(m, n);
    const auto keep = kept_rank(w, thin);
    if (exec.lead()) {
        resize_pair(c, p, keep);
        auto* a_out = c.data + c.offset[p];
        auto* b_out = c.data + c.offset[p+1];
        for (unsigned i = 0; i < m; ++i) copy(a_out + i*keep, w.u + i*thin, keep);
        for (unsigned i = 0; i < keep; ++i)
            for (unsigned j = 0; j < n; ++j) b_out[i*n+j] = w.vh[i*n+j]*w.singular[i];
    }
    exec.sync();
    return WorkError::ok;
}

template<class Exec>
BS_EXEC WorkError apply_local(Exec& exec, Workspace& w, Chain& c, const Plan& plan) {
    if (plan.arity == 1) {
        if (exec.lead()) one(c, plan.targets[0], plan.matrix);
        exec.sync();
        return WorkError::ok;
    }
    const auto a = smaller(plan.targets[0], plan.targets[1]);
    const auto b = plan.targets[0] + plan.targets[1] - a;
    for (unsigned p = b; p > a + 1; --p) {
        const auto err = pair(exec, w, c, p-1, nullptr);
        if (err != WorkError::ok) return err;
    }
    const auto err = pair(exec, w, c, a, plan.matrix, plan.targets[0] > plan.targets[1]);
    if (err != WorkError::ok) return err;
    for (unsigned p = a+1; p < b; ++p) {
        const auto swap = pair(exec, w, c, p, nullptr);
        if (swap != WorkError::ok) return swap;
    }
    return WorkError::ok;
}

struct Candidate {
    unsigned position;
    double maximum, weight_per_byte;
};
BS_HD inline bool better(Candidate a, Candidate b) {
    if (a.maximum != b.maximum) return a.maximum < b.maximum;
    if (a.weight_per_byte != b.weight_per_byte) return a.weight_per_byte < b.weight_per_byte;
    return a.position < b.position;
}
BS_HD inline double magnitude_component(C a) {
    const double re = ::fabs(a.re), im = ::fabs(a.im);
    return re > im ? re : im;
}
BS_HD inline double center_scale(const Chain& c, unsigned p) {
    double scale = 0;
    for (auto i = c.offset[p]; i < c.offset[p+1]; ++i) {
        const double x = magnitude_component(c.data[i]);
        if (x > scale) scale = x;
    }
    return scale;
}

template<class Exec>
BS_EXEC WorkError compress(Exec& exec, Workspace& w, Chain& c, std::size_t budget,
                        unsigned char* out, RawReport& report) {
    if (stored_bytes(c.count, c.rank) <= budget) {
        if (exec.lead()) store(c, out, report);
        return WorkError::ok;
    }
    for (unsigned p = c.count - 1; p > 0; --p) {
        const auto err = left(exec, w, c, p-1);
        if (err != WorkError::ok) return err;
    }
    // Scaling the norm calculation avoids division by an underflowed norm
    // squared for tiny nonzero blocks. It does not change the stored tensors.
    const double scale = center_scale(c, 0);
    if (scale == 0) {
        if (exec.lead()) zero_output(out, c.count, report);
        return WorkError::ok;
    }
    double scaled_norm = 0;
    for (auto i = c.offset[0]; i < c.offset[1]; ++i) {
        const C x = c.data[i];
        scaled_norm += square(C{x.re/scale, x.im/scale});
    }
    for (;;) {
        // Right environment is orthonormal. Each step exposes the Schmidt
        // spectrum across this cut and leaves the next left environment orthonormal.
        for (unsigned p = 0; p + 1 < c.count; ++p) {
            const auto err = right(exec, w, c, p);
            if (err != WorkError::ok) return err;
            if (exec.lead()) w.tail[p] = w.singular[c.rank[p+1]-1];
        }
        exec.sync();
        const auto bytes = stored_bytes(c.count, c.rank);
        if (bytes <= budget) break;
        Candidate best{c.count, 0, 0};
        for (unsigned p = 0; p + 1 < c.count; ++p) {
            const auto rank = c.rank[p+1];
            if (rank == 1) continue;
            const auto l = c.rank[p], r = c.rank[p+2];
            const auto savings = aligned(entries(l, rank)*sizeof(C)) +
                                 aligned(entries(rank, r)*sizeof(C)) -
                                 aligned(entries(l, rank-1)*sizeof(C)) -
                                 aligned(entries(rank-1, r)*sizeof(C));
            const double d = w.tail[p]/scale;
            const double added = d*d/scaled_norm;
            double maximum = 0;
            for (unsigned cut = 0; cut + 1 < c.count; ++cut) {
                const double cost = w.relative[cut] + (cut == p ? added : 0);
                if (cost > maximum) maximum = cost;
            }
            const Candidate next{p, maximum, savings ? added/static_cast<double>(savings) : HUGE_VAL};
            if (best.position == c.count || better(next, best)) best = next;
        }
        if (best.position == c.count) return WorkError::capacity;
        const unsigned p = best.position;
        for (unsigned i = c.count-1; i > p; --i) {
            const auto err = left(exec, w, c, i-1);
            if (err != WorkError::ok) return err;
        }
        const unsigned old_rank = c.rank[p+1];
        if (old_rank > 1) {
            const auto err = right(exec, w, c, p, old_rank-1);
            if (err != WorkError::ok) return err;
            if (exec.lead()) {
                const double s = w.singular[old_rank-1], d = s/scale;
                w.weight[p] += s*s;
                w.relative[p] += d*d/scaled_norm;
            }
        }
        exec.sync();
        if (stored_bytes(c.count, c.rank) <= budget) break;
        for (unsigned i = p+1; i > 0; --i) {
            const auto err = left(exec, w, c, i-1);
            if (err != WorkError::ok) return err;
        }
    }
    if (exec.lead()) {
        store(c, out, report);
        for (unsigned i = 0; i + 1 < c.count; ++i) report.discarded[i] = w.weight[i];
    }
    return WorkError::ok;
}

template<class Exec>
BS_EXEC WorkError run_output(Exec& exec, Workspace& w, const Plan& plan,
                           const unsigned char* in, unsigned char* out,
                           std::size_t stride, std::uint64_t g, RawReport& report) {
    unsigned cur = 0, spare = 2;
    bool found = false;
    if (exec.lead())
        for (unsigned i = 0; i + 1 < plan.locals; ++i)
            report.discarded[i] = w.weight[i] = w.relative[i] = 0;
    for (unsigned t = 0; t < (1u << plan.exchanges); ++t) {
        const auto* p = slot(in, stride, plan.input(g, t));
        if (read<Header>(p).zero) continue;
        auto& term = w.chains[found ? 1 : cur];
        if (exec.lead()) {
            load(term, p, plan.locals);
            for (unsigned j = 0; j < plan.exchanges; ++j) append(term, bit(t, j));
        }
        exec.sync();
        if (found) {
            for (unsigned i = 1; i < plan.locals + plan.exchanges; ++i)
                if (w.chains[cur].rank[i] + term.rank[i] > side) return WorkError::shape;
            if (exec.lead()) add(w.chains[cur], term, w.chains[spare]);
            exec.sync();
            const auto tmp = cur;
            cur = spare;
            spare = tmp;
        }
        found = true;
    }
    if (!found) {
        if (exec.lead()) zero_output(out, plan.locals, report);
        return WorkError::ok;
    }
    auto& c = w.chains[cur];
    if (plan.exchanges) {
        // The L+k-site state is now the coherent sum over all gathered labels.
        // Project in descending site order so unprocessed indices stay valid.
        if (exec.lead())
            for (unsigned j = 0; j < plan.exchanges; ++j)
                project(c, plan.displaced[j], plan.fixed(g, j), w.scratch);
        exec.sync();
        // Shrink redundant legs and bound ranks before routing label sites.
        for (unsigned p = 0; p + 1 < c.count; ++p) {
            const auto err = right(exec, w, c, p);
            if (err != WorkError::ok) return err;
        }
        if (center_scale(c, c.count - 1) == 0) {
            if (exec.lead()) zero_output(out, plan.locals, report);
            return WorkError::ok;
        }
        for (unsigned p = c.count - 1; p > 0; --p) {
            const auto err = left(exec, w, c, p-1);
            if (err != WorkError::ok) return err;
        }
        // Labels were appended in exchange order, highest displaced first.
        // Insert the lower-position label first so it cannot move again.
        for (unsigned i = plan.exchanges; i > 0; --i) {
            const auto j = i-1;
            for (unsigned p = c.count-1; p > plan.displaced[j]; --p) {
                const auto err = pair(exec, w, c, p-1, nullptr);
                if (err != WorkError::ok) return err;
            }
        }
    }
    const auto gate = apply_local(exec, w, c, plan);
    if (gate != WorkError::ok) return gate;
    return compress(exec, w, c, stride, out, report);
}

} // namespace blocksim::detail

#undef BS_EXEC
