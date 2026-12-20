// polaris_kernels_polarization.cu — Sprint #60 Item 8
//
// CUDA kernels для polarization filter (polarization_filter.rs).
//
// Honest scope assessment: polarization operations на Polaris's d_model=3380
// run в microseconds на CPU (project_to_basis 6×3380 = 20K MACs = ~0.011 ms).
// GPU offload overhead (memcpy host↔device, kernel launch) dominates compute —
// would make polarization SLOWER, not faster.
//
// Этот файл provides **batched** polarization kernels для use case когда
// Polaris's swarm evaluates many proposals в parallel (e.g., DARWIN-Gödel
// considers N candidate mutations simultaneously). При N >= 64 batch size
// GPU starts winning over CPU.
//
// Single-call polarization stays на CPU (polarization_filter.rs::select).
// Этот kernel called from future SwarmPolarization wrapper когда batch
// scenarios warrant.
//
// Target: SM89 (RTX 4060 Ada). Block size 128 threads — one per candidate
// в batch.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

extern "C" {

// Batched cone admissibility check.
// proposals: (N_proposals, d) — candidate actions
// cone_basis: (K, d) — soul + conscience axes
// out_admissible: (N_proposals,) — 1 if admissible, 0 if reject
__global__ void polarization_batch_admissibility_kernel(
    const float* proposals,    // (N, d)
    const float* cone_basis,   // (K, d)
    int* out_admissible,       // (N,)
    int N, int K, int d
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    // Compute K projections (proposal · basis_row)
    // Admissible if all K coefficients ≥ -eps (small tolerance).
    const float EPS = 1e-9f;
    int admissible = 1;
    for (int k = 0; k < K; k++) {
        float dot = 0.0f;
        for (int i = 0; i < d; i++) {
            dot += proposals[n * d + i] * cone_basis[k * d + i];
        }
        if (dot < -EPS) {
            admissible = 0;
            break;
        }
    }
    out_admissible[n] = admissible;
}

// Batched GAC mixing kernel: mixed = w·μ + (1-w)·ξ, normalize.
// w_per_proposal: (N,) — concentration weights (computed CPU-side)
// mu_dirs: (N, d) — proposed directions (unit norm assumed)
// noise_dirs: (N, d) — random unit-sphere noise (caller fills cuRAND host-side)
// out: (N, d) — mixed normalized output
__global__ void polarization_batch_gac_mix_kernel(
    const float* w_per_proposal,
    const float* mu_dirs,
    const float* noise_dirs,
    float* out,
    float scale,
    int N, int d
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    float w = w_per_proposal[n];
    int base = n * d;

    // Mix mu и noise
    float sum_sq = 0.0f;
    for (int i = 0; i < d; i++) {
        float mixed = w * mu_dirs[base + i] + (1.0f - w) * noise_dirs[base + i];
        out[base + i] = mixed;
        sum_sq += mixed * mixed;
    }
    float norm = sqrtf(fmaxf(sum_sq, 1e-9f));
    for (int i = 0; i < d; i++) {
        out[base + i] = (out[base + i] / norm) * scale;
    }
}

// C-callable wrappers.

int launch_polarization_batch_admissibility(
    const float* d_proposals,
    const float* d_cone_basis,
    int* d_out_admissible,
    int N, int K, int d,
    cudaStream_t stream
) {
    int block = 128;
    int grid = (N + block - 1) / block;
    polarization_batch_admissibility_kernel<<<grid, block, 0, stream>>>(
        d_proposals, d_cone_basis, d_out_admissible, N, K, d
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_polarization_batch_admissibility: %s\n",
                cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

int launch_polarization_batch_gac_mix(
    const float* d_w_per_proposal,
    const float* d_mu_dirs,
    const float* d_noise_dirs,
    float* d_out,
    float scale,
    int N, int d,
    cudaStream_t stream
) {
    int block = 128;
    int grid = (N + block - 1) / block;
    polarization_batch_gac_mix_kernel<<<grid, block, 0, stream>>>(
        d_w_per_proposal, d_mu_dirs, d_noise_dirs, d_out, scale, N, d
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_polarization_batch_gac_mix: %s\n",
                cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

} // extern "C"
