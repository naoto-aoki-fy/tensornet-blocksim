# Simulator guide

## Build and run

The default build requires a C++17 compiler and CMake 3.25 or newer. It builds the public API and CPU reference tests, with no CUDA dependency. Constructing a public `Simulator` in that build reports `backend_unavailable`.

The GPU build targets one NVIDIA Hopper SM90 device. It requires CUDA Toolkit 13.0 or newer and a MathDx release with complex GESVD singular vectors and the fatbin CMake target. The implementation targets the cuSolverDx 0.6 API. See the [NVIDIA installation guide](https://docs.nvidia.com/cuda/cusolverdx/0.6.0/get_started/installation.html).

```sh
cmake -S . -B build-cuda -DBLOCKSIM_ENABLE_CUDA=ON -Dmathdx_ROOT=/path/to/mathdx
cmake --build build-cuda
ctest --test-dir build-cuda --output-on-failure
```

Link the CMake target `blocksim` and include `<blocksim/simulator.hpp>`.

```cpp
#include <blocksim/simulator.hpp>
#include <cmath>

using namespace blocksim;

Simulator state({5, 3, 512});
const double d = std::sqrt(0.5);
state.apply(4, Matrix1{d, d, d, -d});  // A global target is exchanged into the MPS.
const Complex amplitude = state.amplitude(1u << 4);  // Approximately d.
```

`Options` takes the total qubits, local qubits, slot capacity in bytes, optional CUDA grid size, and optional CUDA device index. The range is `0 <= L <= N <= 63`. A default grid size of zero selects the GPU's SM count. The capacity must be a multiple of 64 and at least `Simulator::minimum_block_size(L)`. The minimum includes the block header, per-site descriptors, aligned rank-one tensor data, and padding. Each of the two fixed-slot arrays consumes `2^(N-L) * capacity` bytes. Reports and per-worker workspaces are separate allocations.

Both gate types take a row-major unitary with output rows and input columns. In the 4×4 basis the first qubit argument is the least significant bit, regardless of its physical location. Logical amplitude indices use the initial logical order, including after exchanges. Calls are synchronous. A failed gate leaves the previous committed slots and logical placement unchanged.

## Representation and execution

Each physical index `(g << L) | l` is represented by the amplitude at local value `l` in the MPS at `base + g * capacity`. The library stores the weight and complex phase in the tensor entries. It does not normalize individual MPS blocks. A zero slot has a separate zero marker and a rank-one layout.

Local one-site gates change just the target tensor. Local two-site gates move the sites together by physical SWAPs, contract, apply the matrix, split by SVD, then undo the SWAPs. For an exchange, the two lists of exchanged positions are ordered from highest to lowest. Local gate targets are excluded from displacement. A CUDA block gathers the relevant input MPSs and appends a product label for each input branch. Their coherent direct sum is an extended MPS. The block projects displaced sites onto the output global values, moves the appended labels into their new local positions, and applies the gate.

Each CUDA block completes its own output slots in a grid-stride loop, reusing its MPS, SVD, and compression workspace. GESVD runs collectively inside the CUDA block. It uses a 32×32 complex-double descriptor with zero padding for smaller shapes and consumes the returned right factor as Vᴴ. This version rejects intermediate bonds above 32, and any actual SVD matrix with a row or column count above 32. It checks descriptor resource limits before launching and dynamically checks each intermediate's shape before use. A circuit with a small final representation can still fail if an exact intermediate exceeds this limit. A nonzero GESVD status fails the gate. Other outputs always read from the same input array, and the output array is published only after all outputs succeed.

## Compression and diagnostics

Intermediate tensors can exceed the slot budget. Before storing, an over-budget block is canonicalized, and each eligible cut proposes dropping its smallest singular value. The score is the maximum cumulative discarded weight across the cuts after adding the candidate, relative to the block's norm squared at the start of compression. Ties in the computed score are broken by lower additional weight per padded byte saved, then lower physical cut index. A candidate that saves no padded bytes in that step has an infinite secondary score but can still be selected. A later reduction can cross a padding boundary. Each accepted reduction changes the state used to evaluate the remaining candidates. Zero blocks bypass the relative score.

The gate report is indexed by output global value. Each entry contains the actual padded storage size, final bond ranks, and cumulative absolute discarded squared singular values at each physical cut. Cut zero is between physical local sites zero and one. These diagnostics are not an error bound for any individual logical qubit. For that comparison, use its reduced density matrix and keep in mind that compression can reduce the trace. The library does not renormalize after truncation.

## Verification status

| Check | Status |
| --- | --- |
| CPU layout and overflow, slot spacing, padded-byte accounting, placement and exchange mapping | Tested |
| Shared MPS operations against a dense reference at a maximum absolute amplitude error of 10⁻¹¹, using a test-only CPU SVD | Tested |
| CPU compression weights and ranks, per-qubit reduced density matrices, grid-stride coverage, and atomic failure handling | Tested |
| CUDA compilation and device linking | Unverified |
| On-device cuSolverDx GESVD execution and status handling | Unverified |
| Amplitude accuracy, compression and failure behavior on GPU hardware | Unverified |

The CUDA test suite runs the dense-reference and compression circuits through the public GPU API and checks that a gate needing an unsupported shape preserves the preceding state. No CUDA dependencies or GPU hardware were introduced for CPU verification.
