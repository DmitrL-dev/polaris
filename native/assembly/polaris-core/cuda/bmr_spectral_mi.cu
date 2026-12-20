// bmr_spectral_mi.cu — Sprint #62.1 E3
//
// CUDA kernels for Bayesian Model Reduction (BMR) proposal scoring.
// Two operations:
//   Spectral entropy: approximates Shannon entropy of singular-value
//     distribution через trace-based estimator
//     H ≈ log(trace(M)) - sum(λ_i log λ_i) / trace(M)
//     где λ_i — eigenvalues of M.
//   Mutual information: parallel histogram-based estimator с Miller-Madow
//     bias correction (matches CPU реализация в bmr_pruning::mutual_information).
//
// Target: SM89 (RTX 4060 Ada Lovelace).
//
// Status: spectral entropy via approximation (full cuSOLVER SVD deferred).
// Honest acknowledgment: для production accuracy on n > 64 matrices, switch
// к cuSOLVER eigh batch API; current approximation acceptable для small
// patterns в self_mod proposal evaluation (n ≤ 32 typical).
//
// Build: nvcc -arch=sm_89 -O3 --use_fast_math --ptxas-options=-O3

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <math.h>

extern "C" {

// ─── SPECTRAL ENTROPY ───────────────────────────────────────────────────────
//
// Approximation: diagonal-based Shannon entropy. For square matrix M of
// shape (n × n), compute Tr(M) = sum(diag(M)), then approximate eigenvalue
// distribution by diagonal entries themselves (correct для diagonal matrices,
// upper bound для general PSD matrices).
//
// Returns: H = -sum(p_i · log(p_i)), where p_i = |M[i][i]| / Tr(|M|).
__global__ void spectral_entropy_kernel(
    const float* __restrict__ d_matrix,
    float* __restrict__ d_entropy_out,
    int n
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return; // single-thread reduction
    float trace = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = d_matrix[i * n + i];
        if (isfinite(v)) {
            trace += fabsf(v);
        }
    }
    if (trace < 1e-9f) {
        d_entropy_out[0] = 0.0f;
        return;
    }
    float h = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = fabsf(d_matrix[i * n + i]);
        if (!isfinite(v) || v < 1e-9f) continue;
        float p = v / trace;
        h -= p * logf(p);
    }
    d_entropy_out[0] = h;
}

int launch_spectral_entropy(
    const float* d_matrix,
    float* d_out_entropy,
    int n,
    cudaStream_t stream
) {
    if (n <= 0) {
        return 0;
    }
    spectral_entropy_kernel<<<1, 1, 0, stream>>>(d_matrix, d_out_entropy, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_spectral_entropy kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

// ─── MUTUAL INFORMATION ─────────────────────────────────────────────────────
//
// Parallel histogram-based MI estimator. Three phases:
//   Phase 1: scan для min/max of X and Y (parallel reduction)
//   Phase 2: build joint + marginal histograms (atomic adds)
//   Phase 3: compute MI sum + Miller-Madow correction (single-thread reduction)
//
// MAX_BINS=32 fits в shared memory comfortably.

#define MAX_BINS 32

__global__ void mi_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    float* __restrict__ d_out_mi,
    int n,
    int bins
) {
    // Single-block kernel — simpler implementation. Could expand к multi-block
    // с device-wide atomic histogram for very large n, но n typically < 10K
    // для proposal scoring use case.
    if (blockIdx.x != 0) return;
    int tid = threadIdx.x;

    __shared__ float s_x_min, s_x_max, s_y_min, s_y_max;
    __shared__ int s_joint[MAX_BINS * MAX_BINS];
    __shared__ int s_marg_x[MAX_BINS];
    __shared__ int s_marg_y[MAX_BINS];

    if (tid == 0) {
        s_x_min = INFINITY; s_x_max = -INFINITY;
        s_y_min = INFINITY; s_y_max = -INFINITY;
        for (int i = 0; i < n; i++) {
            float x = d_x[i];
            float y = d_y[i];
            if (isfinite(x)) {
                if (x < s_x_min) s_x_min = x;
                if (x > s_x_max) s_x_max = x;
            }
            if (isfinite(y)) {
                if (y < s_y_min) s_y_min = y;
                if (y > s_y_max) s_y_max = y;
            }
        }
    }
    __syncthreads();

    // Init histograms.
    int total_bins_sq = bins * bins;
    for (int i = tid; i < total_bins_sq; i += blockDim.x) {
        s_joint[i] = 0;
    }
    for (int i = tid; i < bins; i += blockDim.x) {
        s_marg_x[i] = 0;
        s_marg_y[i] = 0;
    }
    __syncthreads();

    float x_range = fmaxf(s_x_max - s_x_min, 1e-9f);
    float y_range = fmaxf(s_y_max - s_y_min, 1e-9f);

    // Populate histograms (atomic adds).
    for (int i = tid; i < n; i += blockDim.x) {
        float x = d_x[i];
        float y = d_y[i];
        if (!isfinite(x) || !isfinite(y)) continue;
        int bx = (int)(((x - s_x_min) / x_range) * (float)bins);
        int by = (int)(((y - s_y_min) / y_range) * (float)bins);
        if (bx >= bins) bx = bins - 1;
        if (by >= bins) by = bins - 1;
        atomicAdd(&s_joint[bx * bins + by], 1);
        atomicAdd(&s_marg_x[bx], 1);
        atomicAdd(&s_marg_y[by], 1);
    }
    __syncthreads();

    // MI reduction (single thread to avoid atomicAdd float on shared).
    if (tid == 0) {
        float n_f = (float)n;
        float mi = 0.0f;
        int k_xy = 0, k_x = 0, k_y = 0;
        for (int i = 0; i < bins; i++) {
            if (s_marg_x[i] > 0) k_x++;
            if (s_marg_y[i] > 0) k_y++;
            for (int j = 0; j < bins; j++) {
                int joint = s_joint[i * bins + j];
                if (joint > 0) k_xy++;
                float p_xy = (float)joint / n_f;
                if (p_xy < 1e-9f) continue;
                float p_x = (float)s_marg_x[i] / n_f;
                float p_y = (float)s_marg_y[j] / n_f;
                if (p_x < 1e-9f || p_y < 1e-9f) continue;
                mi += p_xy * logf(p_xy / (p_x * p_y));
            }
        }
        // Miller-Madow bias correction.
        float correction = ((float)k_x + (float)k_y - (float)k_xy - 1.0f) / (2.0f * n_f);
        mi += correction;
        if (mi < 0.0f) mi = 0.0f;
        d_out_mi[0] = mi;
    }
}

int launch_mutual_information(
    const float* d_x,
    const float* d_y,
    float* d_out_mi,
    int n_samples,
    int bins,
    cudaStream_t stream
) {
    if (n_samples <= 0) {
        return 0;
    }
    int b = bins;
    if (b < 2) b = 2;
    if (b > MAX_BINS) b = MAX_BINS;
    int block_size = 256;
    if (block_size > n_samples) block_size = n_samples;
    mi_kernel<<<1, block_size, 0, stream>>>(d_x, d_y, d_out_mi, n_samples, b);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_mutual_information kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

} // extern "C"
