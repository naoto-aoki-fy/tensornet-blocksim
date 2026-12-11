#include <cuda_runtime.h>
#include <cusolverdx.hpp>

#include "mps.hpp"
#include "state.hpp"

namespace blocksim::detail {
namespace {

using namespace cusolverdx;
using Description = decltype(Size<side, side>() + Precision<double>() + Type<type::complex>()
                            + Function<function::gesvd>() + Arrangement<col_major>()
                            + Job<job::some_vectors, job::some_vectors>() + Block());
static_assert(is_supported_v<Description, 900>, "GESVD exceeds the SM90 shared-memory limit");
using Solver = decltype(Description() + SM<900>());
using DxComplex = Solver::a_data_type;

struct alignas(16) SolverStorage {
    alignas(16) DxComplex a[side*side], u[side*side], vh[side*side];
    alignas(16) DxComplex work[Solver::workspace_size ? Solver::workspace_size : 1];
    alignas(16) double s[side];
    Solver::status_type info;
};

struct GpuExec {
    SolverStorage& smem;
    __device__ unsigned lane() const {
        return threadIdx.x + blockDim.x*(threadIdx.y + blockDim.y*threadIdx.z);
    }
    __device__ unsigned width() const { return blockDim.x*blockDim.y*blockDim.z; }
    __device__ bool lead() const { return lane() == 0; }
    __device__ void sync() const { __syncthreads(); }

    __device__ WorkError svd(Workspace& w, unsigned m, unsigned n) {
        // A fixed descriptor and zero padding cover every nonempty shape
        // up to side x side. The stored thin factors use only actual rows/cols.
        for (unsigned i = lane(); i < side*side; i += width()) {
            const unsigned row = i % side, col = i / side;
            const C x = row < m && col < n ? w.matrix[row*n+col] : C{};
            smem.a[i] = DxComplex{x.re, x.im};
        }
        if (lead()) smem.info = 0;
        sync();
        Solver().execute(smem.a, smem.s, smem.u, smem.vh, smem.work, &smem.info);
        sync();
        if (smem.info != 0) return WorkError::svd;
        const unsigned thin = smaller(m, n);
        for (unsigned i = 0; i < thin; ++i)
            if (!::isfinite(smem.s[i]) || smem.s[i] < 0) return WorkError::svd;
        bool nonfinite = false;
        for (unsigned i = lane(); i < m*thin; i += width()) {
            const auto x = smem.u[(i % thin)*side + i/thin];
            nonfinite |= !::isfinite(x.x) || !::isfinite(x.y);
            w.u[i] = {x.x, x.y};
        }
        for (unsigned i = lane(); i < thin*n; i += width()) {
            const auto x = smem.vh[(i % n)*side + i/n];
            nonfinite |= !::isfinite(x.x) || !::isfinite(x.y);
            w.vh[i] = {x.x, x.y}; // Already V^H, not V.
        }
        for (unsigned i = lane(); i < thin; i += width()) w.singular[i] = smem.s[i];
        return __syncthreads_or(nonfinite) ? WorkError::svd : WorkError::ok;
    }
};

__global__ void initialize(unsigned char* in, Layout layout) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x)*blockDim.x;
    for (std::uint64_t g = static_cast<std::uint64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
         g < layout.blocks; g += stride)
        product_zero_state(slot(in, layout.stride, g), layout.locals, g != 0);
}

__global__ void gate_kernel(Layout layout, Plan plan, const unsigned char* in,
                            unsigned char* out, Workspace* work, C* arenas,
                            std::size_t arena, RawReport* diagnostics, int* error) {
    extern __shared__ __align__(16) unsigned char shared[];
    GpuExec exec{*reinterpret_cast<SolverStorage*>(shared)};
    auto& w = work[blockIdx.x];
    if (exec.lead())
        for (unsigned i = 0; i < 3; ++i)
            w.chains[i].data = arenas + (static_cast<std::size_t>(blockIdx.x)*3+i)*arena;
    exec.sync();
    for (std::uint64_t g = blockIdx.x; g < layout.blocks; g = advance(g, gridDim.x)) {
        const auto err = run_output(exec, w, plan, in, slot(out, layout.stride, g),
                                    layout.stride, g, diagnostics[g]);
        if (err != WorkError::ok) {
            if (exec.lead()) atomicCAS(error, 0, static_cast<int>(err));
            return;
        }
        exec.sync(); // The next slot on this CUDA block may reuse all workspace.
    }
}

void check(cudaError_t code) {
    if (code != cudaSuccess)
        throw Error(code == cudaErrorNoDevice || code == cudaErrorInsufficientDriver
                        ? ErrorCode::backend_unavailable : ErrorCode::backend_failure,
                    cudaGetErrorString(code));
}

class DeviceScope {
public:
    explicit DeviceScope(int device) {
        check(cudaGetDevice(&previous_));
        if (previous_ != device) check(cudaSetDevice(device));
    }
    ~DeviceScope() { (void)cudaSetDevice(previous_); }
private:
    int previous_{};
};

template<class T>
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { release(); }
    void allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max()/sizeof(T))
            throw Error(ErrorCode::allocation_overflow, "CUDA allocation size overflows size_t");
        void* p = nullptr;
        check(cudaMalloc(&p, count*sizeof(T)));
        data_ = static_cast<T*>(p);
    }
    void release() noexcept {
        if (data_) (void)cudaFree(data_);
        data_ = nullptr;
    }
    T* get() const { return data_; }
private:
    T* data_ = nullptr;
};

class CudaBackend final : public Backend {
public:
    CudaBackend(Layout layout, const Options& options)
        : layout_(layout), device_(options.device), arena_(arena_elements(layout)) {
        // Keep construction-time cleanup on the owning device if any allocation fails.
        DeviceScope device(device_);
        try {
            cudaDeviceProp props{};
            check(cudaGetDeviceProperties(&props, device_));
            if (props.major != 9 || props.minor != 0)
                throw Error(ErrorCode::backend_unavailable, "this build targets an SM90 GPU");
            grid_ = options.launch_blocks ? options.launch_blocks : props.multiProcessorCount;
            if (!grid_ || grid_ > static_cast<unsigned>(props.maxGridSize[0]))
                throw Error(ErrorCode::invalid_argument, "CUDA grid size is out of range");
            cudaFuncAttributes attrs{};
            check(cudaFuncGetAttributes(&attrs, gate_kernel));
            shared_ = std::max<std::size_t>(sizeof(SolverStorage), Solver::get_shared_memory_size());
            const dim3 block = Solver::block_dim;
            if (shared_ + attrs.sharedSizeBytes > props.sharedMemPerBlockOptin ||
                block.x*block.y*block.z > static_cast<unsigned>(attrs.maxThreadsPerBlock))
                throw Error(ErrorCode::unsupported_shape, "GESVD descriptor exceeds CUDA block resource limits");
            check(cudaFuncSetAttribute(gate_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(shared_)));
            slots_[0].allocate(layout_.array_bytes);
            slots_[1].allocate(layout_.array_bytes);
            if (layout_.locals) {
                if (arena_ > std::numeric_limits<std::size_t>::max()/3/grid_)
                    throw Error(ErrorCode::allocation_overflow, "CUDA workspace size overflows size_t");
                work_.allocate(grid_);
                arenas_.allocate(arena_*3*grid_);
                error_.allocate(1);
            }
            initialize<<<grid_, 128>>>(slots_[0].get(), layout_);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
        } catch (...) {
            release();
            throw;
        }
    }

    ~CudaBackend() override {
        int previous;
        if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
            release();
            (void)cudaSetDevice(previous);
        }
    }

    std::vector<RawReport> evaluate(const Plan& plan) override {
        DeviceScope device(device_);
        std::vector<RawReport> diagnostics(layout_.blocks);
        Buffer<RawReport> raw;
        raw.allocate(layout_.blocks);
        check(cudaMemset(raw.get(), 0, diagnostics.size()*sizeof(RawReport)));
        check(cudaMemset(error_.get(), 0, sizeof(int)));
        gate_kernel<<<grid_, Solver::block_dim, shared_>>>(
            layout_, plan, slots_[active_].get(), slots_[1-active_].get(), work_.get(),
            arenas_.get(), arena_, raw.get(), error_.get());
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        int error;
        check(cudaMemcpy(&error, error_.get(), sizeof(error), cudaMemcpyDeviceToHost));
        if (error != 0) work_failed(static_cast<WorkError>(error));
        check(cudaMemcpy(diagnostics.data(), raw.get(), diagnostics.size()*sizeof(RawReport),
                         cudaMemcpyDeviceToHost));
        return diagnostics;
    }

    void commit() noexcept override { active_ = 1-active_; }

    std::vector<unsigned char> read_slot(std::uint64_t g) const override {
        DeviceScope device(device_);
        const auto* p = slot(slots_[active_].get(), layout_.stride, g);
        Header h{};
        check(cudaMemcpy(&h, p, sizeof(h), cudaMemcpyDeviceToHost));
        std::vector<unsigned char> result(h.used);
        check(cudaMemcpy(result.data(), p, result.size(), cudaMemcpyDeviceToHost));
        return result;
    }

private:
    void release() noexcept {
        error_.release();
        arenas_.release();
        work_.release();
        slots_[0].release();
        slots_[1].release();
    }

    Layout layout_;
    int device_;
    std::size_t arena_, shared_ = 0;
    unsigned grid_ = 0, active_ = 0;
    Buffer<unsigned char> slots_[2];
    Buffer<Workspace> work_;
    Buffer<C> arenas_;
    Buffer<int> error_;
};

} // namespace

std::unique_ptr<Backend> make_backend(const Layout& layout, const Options& options) {
    return std::make_unique<CudaBackend>(layout, options);
}
} // namespace blocksim::detail
