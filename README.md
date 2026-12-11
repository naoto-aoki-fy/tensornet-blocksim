# blocksim

A C++17 quantum circuit simulator that stores complex double-precision MPS blocks in fixed-capacity slots on one NVIDIA GPU.

Run the dependency-free CPU reference tests:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

See [the simulator guide](docs/simulator.md) for the CUDA build, API example, capacity rules, and verification status.
