#include "state.hpp"

namespace blocksim::detail {
std::unique_ptr<Backend> make_backend(const Layout&, const Options&) {
    throw Error(ErrorCode::backend_unavailable, "build with BLOCKSIM_ENABLE_CUDA to use the GPU simulator");
}
}
