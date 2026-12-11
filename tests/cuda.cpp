#include "circuits.hpp"

int main() {
    using namespace test;
    try {
        for (unsigned grid : {0u, 3u, 12u}) {
            Simulator s({7,4,4096,grid});
            verify_exact(s, 4096);
        }
        compression_cases([](const Options& o) { return Simulator(o); });

        Simulator limits({12,12,1u<<20,1});
        verify_shape_limit(limits);
        std::cout << "CUDA dense-reference, compression and transaction checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
