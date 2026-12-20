// swr_consolidate.cu — Sprint #62.1 E1
//
// CUDA kernel for Sharp-Wave Ripple (SWR) episode consolidation,
// time_compressed_dreaming.rs::consolidate_compressed GPU-path.
//
// Algorithm (CPU reference in time_compressed_dreaming.rs):
//   for each sample s in compressed.samples:
//     scale = learning_rate * s.salience
//     for each dim i in [0, d_model):
//       target[i] += scale * s.state[i]
//
// Parallel approach: 1 thread per target dim, each thread reduces across
// all samples. O(M) work per thread, M threads total. Memory: read M
// state vectors + M saliences, write 1 target vector.
//
// Target: SM89 (RTX 4060 Ada Lovelace). Block size 256; grid size
// ceil(d_model / 256) — typical d_model=3380 → 14 blocks.
//
// Inputs (device pointers, FP32, row-major):
//   d_target: (d_model)         — accumulator, modified in-place
//   d_samples: (n_samples * d_model)  — flat row-major sample matrix
//   d_saliences: (n_samples)    — salience [0, 1] per sample
//
// NaN safety: kernel skips samples с non-finite salience or state values.
// Matches CPU reference в `consolidate_compressed`.
//
// Build: nvcc -arch=sm_89 -O3 --use_fast_math --ptxas-options=-O3

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

extern "C" {

// Parallel reduction kernel: each thread handles ONE target dim, reducing
// across all samples. Sample-wise loop fits в L1/L2 — выгодно when
// n_samples small (≤ a few hundred typical for SWR replay).
__global__ void swr_consolidate_kernel(
    float* __restrict__ d_target,
    const float* __restrict__ d_samples,
    const float* __restrict__ d_saliences,
    int n_samples,
    int d_model,
    float learning_rate
) {
    int dim = blockIdx.x * blockDim.x + threadIdx.x;
    if (dim >= d_model) return;

    float accum = 0.0f;
    for (int s = 0; s < n_samples; s++) {
        float salience = d_saliences[s];
        // Skip non-finite salience.
        if (!isfinite(salience)) continue;
        float scale = learning_rate * salience;
        if (!isfinite(scale)) continue;
        // Row-major: sample s starts at offset s * d_model.
        float v = d_samples[s * d_model + dim];
        if (!isfinite(v)) continue;
        accum += scale * v;
    }
    // In-place atomic increment (parallel kernel may overlap с other passes).
    // For E1, only one launch per consolidation — direct write safe.
    d_target[dim] += accum;
}

// C-callable wrapper. Returns 0 on success, error code on failure.
int launch_swr_consolidate(
    float* d_target,
    const float* d_samples,
    const float* d_saliences,
    int n_samples,
    int d_model,
    float learning_rate,
    cudaStream_t stream
) {
    if (n_samples <= 0 || d_model <= 0) {
        return 0; // no-op, не error
    }
    int block = 256;
    int grid = (d_model + block - 1) / block;
    swr_consolidate_kernel<<<grid, block, 0, stream>>>(
        d_target,
        d_samples,
        d_saliences,
        n_samples,
        d_model,
        learning_rate
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_swr_consolidate kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

} // extern "C"
