// dnc_attention.cu — Sprint #62.1 E2
//
// CUDA kernels for Hebbian DNC content-addressable memory.
// Two operations:
//   READ:  scores[i] = M[i] · query
//          weights[i] = softmax(scores[i] / tau)
//          output = sum_i(weights[i] · M[i])
//   WRITE: M[slot] += eta · pattern    (Hebbian increment)
//
// Target: SM89 (RTX 4060 Ada Lovelace).
// Memory layout: M is (n_slots × d_model) FP32 row-major.
//
// Status: kernels callable, CPU fallback в hebbian_dnc.rs preserved для
// graceful degradation if `cuda_dnc` feature off or launch fails.
//
// Build: nvcc -arch=sm_89 -O3 --use_fast_math --ptxas-options=-O3

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <math.h>

extern "C" {

// ─── DNC READ ────────────────────────────────────────────────────────────────
//
// Phase 1: compute scores[i] = M[i] · query  (parallel over slots).
__global__ void dnc_score_kernel(
    const float* __restrict__ d_memory,
    const float* __restrict__ d_query,
    float* __restrict__ d_scores,
    int n_slots,
    int d_model
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_slots) return;
    float dot = 0.0f;
    const float* row = d_memory + slot * d_model;
    for (int d = 0; d < d_model; d++) {
        float a = row[d];
        float b = d_query[d];
        if (isfinite(a) && isfinite(b)) {
            dot += a * b;
        }
    }
    d_scores[slot] = dot;
}

// Phase 2: in-place softmax с temperature. Implemented as max-shift +
// exp + normalize. Single block reduction — assumes n_slots ≤ 8192
// (typical для substrate's DNC config: 8192 slots).
__global__ void dnc_softmax_kernel(
    float* __restrict__ d_scores,
    int n_slots,
    float tau
) {
    __shared__ float s_max;
    __shared__ float s_sum;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Find max за numerical stability.
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < n_slots; i++) {
            float v = d_scores[i];
            if (isfinite(v) && v > m) m = v;
        }
        s_max = m;
    }
    __syncthreads();

    // Exponentiate с max-shift.
    float t = tau > 1e-3f ? tau : 1e-3f;
    for (int i = tid; i < n_slots; i += stride) {
        float v = d_scores[i];
        float e = isfinite(v) ? expf((v - s_max) / t) : 0.0f;
        d_scores[i] = e;
    }
    __syncthreads();

    // Reduce sum.
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n_slots; i++) {
            sum += d_scores[i];
        }
        s_sum = sum > 1e-9f ? sum : 1e-9f;
    }
    __syncthreads();

    // Normalize.
    for (int i = tid; i < n_slots; i += stride) {
        d_scores[i] /= s_sum;
    }
}

// Phase 3: weighted sum output[d] = sum_i(weights[i] · M[i][d]).
// One thread per output dim.
__global__ void dnc_readout_kernel(
    const float* __restrict__ d_memory,
    const float* __restrict__ d_weights,
    float* __restrict__ d_output,
    int n_slots,
    int d_model
) {
    int dim = blockIdx.x * blockDim.x + threadIdx.x;
    if (dim >= d_model) return;
    float accum = 0.0f;
    for (int slot = 0; slot < n_slots; slot++) {
        float w = d_weights[slot];
        if (!isfinite(w)) continue;
        float v = d_memory[slot * d_model + dim];
        if (!isfinite(v)) continue;
        accum += w * v;
    }
    d_output[dim] = accum;
}

// Orchestrates 3-phase read. d_scratch reused as scores → softmax weights.
int launch_dnc_read(
    const float* d_memory,
    const float* d_query,
    float* d_output,
    float* d_scratch,    // n_slots floats
    int n_slots,
    int d_model,
    float tau,
    cudaStream_t stream
) {
    if (n_slots <= 0 || d_model <= 0) return 0;

    // Phase 1: scores.
    int block1 = 256;
    int grid1 = (n_slots + block1 - 1) / block1;
    dnc_score_kernel<<<grid1, block1, 0, stream>>>(
        d_memory, d_query, d_scratch, n_slots, d_model
    );

    // Phase 2: softmax (single block, intra-block reduction).
    int sb = 1024;
    if (sb > n_slots) sb = n_slots;
    dnc_softmax_kernel<<<1, sb, 0, stream>>>(d_scratch, n_slots, tau);

    // Phase 3: weighted readout.
    int block3 = 256;
    int grid3 = (d_model + block3 - 1) / block3;
    dnc_readout_kernel<<<grid3, block3, 0, stream>>>(
        d_memory, d_scratch, d_output, n_slots, d_model
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_dnc_read kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

// ─── DNC WRITE ───────────────────────────────────────────────────────────────
//
// Hebbian increment: M[slot][d] += eta · pattern[d].
// One thread per d_model dim.
__global__ void dnc_write_kernel(
    float* __restrict__ d_memory,
    const float* __restrict__ d_pattern,
    int slot,
    int d_model,
    float eta
) {
    int dim = blockIdx.x * blockDim.x + threadIdx.x;
    if (dim >= d_model) return;
    float p = d_pattern[dim];
    if (!isfinite(p)) return;
    float delta = eta * p;
    if (!isfinite(delta)) return;
    d_memory[slot * d_model + dim] += delta;
}

int launch_dnc_write(
    float* d_memory,
    const float* d_pattern,
    int slot_idx,
    int n_slots,
    int d_model,
    float eta,
    cudaStream_t stream
) {
    if (slot_idx < 0 || slot_idx >= n_slots || d_model <= 0) {
        return -1; // bad args
    }
    int block = 256;
    int grid = (d_model + block - 1) / block;
    dnc_write_kernel<<<grid, block, 0, stream>>>(
        d_memory, d_pattern, slot_idx, d_model, eta
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_dnc_write kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

} // extern "C"
