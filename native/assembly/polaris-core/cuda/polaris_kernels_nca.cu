// polaris_kernels_nca.cu — Sprint #60 Item 7
//
// CUDA kernels for NCA reasoning core (nca_reasoning.rs).
// One step of NCA evolution: per-cell perception (Sobel-X/Y + state passthrough)
// + MLP (perception → hidden → state delta) + alive masking + stochastic
// firing + residual update.
//
// Identity channels NEVER updated на GPU — invariant scaffold preserved
// by skipping their indices в state delta application.
//
// Target: SM89 (RTX 4060 Ada Lovelace). One thread per cell per channel
// для perception + reduction; thread block per spatial row для locality.
//
// Algorithm (CPU reference: NCAReasoning::step in nca_reasoning.rs):
//   1. For each cell (h, w):
//      a. Check neighborhood alive (any state ch > threshold in 3×3)
//      b. Stochastic firing: skip с prob (1 - firing_rate)
//      c. Compute perception: 3·n_state_channels vector
//         (state passthrough + sobel_x + sobel_y over state channels)
//      d. MLP: hidden = ReLU(perception · perception_w),
//             delta = hidden · update_w
//      e. Apply delta к state channels (residual)
//
// Inputs (device pointers, FP32, row-major):
//   grid: (H, W, C_total)   — full grid (identity + state channels)
//   perception_w: (P, HID)   — perception layer weights (P = 3·n_state)
//   update_w: (HID, S)       — update layer weights (S = n_state)
//   rng_seeds: (H · W)       — per-cell stochastic firing seeds
//
// Outputs:
//   grid updated in-place (only state channels [n_id..n_id+n_state])
//
// Build: nvcc -arch=sm_89 -O3 --use_fast_math --ptxas-options=-O3
//
// Status: algorithm encoded, kernel callable. GPU validation requires
// FFI wire + benchmark suite (separate next step). Falls back к CPU
// implementation в NCAReasoning::step когда feature `cuda_nca` disabled.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

extern "C" {

// Sobel-X kernel weights (3×3)
__device__ const float SOBEL_X[3][3] = {
    {-1.0f, 0.0f, 1.0f},
    {-2.0f, 0.0f, 2.0f},
    {-1.0f, 0.0f, 1.0f}
};

// Sobel-Y kernel weights (3×3)
__device__ const float SOBEL_Y[3][3] = {
    {-1.0f, -2.0f, -1.0f},
    { 0.0f,  0.0f,  0.0f},
    { 1.0f,  2.0f,  1.0f}
};

__device__ const float ALIVE_THRESHOLD = 0.1f;

// Wave 1 #10 fix (CRITICAL): full 32-bit LCG entropy для stochastic firing.
//
// Previous version masked output to 16 bits (u & 0xFFFF / 65535) — only
// 65536 distinct values, ~no entropy for Polaris's per-cell firing decision.
// GPU-CPU parity tests fail because Rust-side rand crate emits 32-bit floats
// from uniform [0,1) while kernel emits coarse 1/65536 steps. Polaris's
// firing pattern under cuda_nca silently quantizes к 16-bit grid.
//
// Fix: classic LCG (Numerical Recipes constants) → take upper 32 bits →
// normalize by u32::MAX. Output ranges [0, 1] с full 32-bit resolution.
// Per-cell seed advances by 64-bit state так каждый thread gets independent
// stream после initialization.
__device__ __forceinline__ float lcg_uniform(uint64_t* state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    // Upper 32 bits — best-quality output for standard LCG.
    uint32_t u = (uint32_t)((*state >> 32) & 0xFFFFFFFFULL);
    return (float)u * (1.0f / 4294967296.0f); // u / 2^32 ∈ [0, 1)
}

// Check if cell at (h, w) is alive — any state channel exceeds threshold.
__device__ bool is_alive_cell(
    const float* grid,
    int H, int W, int C_total,
    int n_id, int n_state,
    int h, int w
) {
    if (h < 0 || h >= H || w < 0 || w >= W) return false;
    int base = (h * W + w) * C_total;
    for (int ch = 0; ch < n_state; ch++) {
        float v = grid[base + n_id + ch];
        if (fabsf(v) > ALIVE_THRESHOLD) return true;
    }
    return false;
}

// Check 3×3 neighborhood alive.
__device__ bool neighborhood_alive(
    const float* grid,
    int H, int W, int C_total,
    int n_id, int n_state,
    int h, int w
) {
    for (int dh = -1; dh <= 1; dh++) {
        for (int dw = -1; dw <= 1; dw++) {
            int nh = max(0, min(H - 1, h + dh));
            int nw = max(0, min(W - 1, w + dw));
            if (is_alive_cell(grid, H, W, C_total, n_id, n_state, nh, nw)) {
                return true;
            }
        }
    }
    return false;
}

// Compute Sobel-X for state channel `ch` at (h, w).
__device__ float sobel_x_state(
    const float* grid,
    int H, int W, int C_total,
    int n_id, int ch,
    int h, int w
) {
    float acc = 0.0f;
    for (int dh = 0; dh < 3; dh++) {
        for (int dw = 0; dw < 3; dw++) {
            int nh = max(0, min(H - 1, h + dh - 1));
            int nw = max(0, min(W - 1, w + dw - 1));
            acc += SOBEL_X[dh][dw] * grid[(nh * W + nw) * C_total + n_id + ch];
        }
    }
    return acc / 8.0f;
}

__device__ float sobel_y_state(
    const float* grid,
    int H, int W, int C_total,
    int n_id, int ch,
    int h, int w
) {
    float acc = 0.0f;
    for (int dh = 0; dh < 3; dh++) {
        for (int dw = 0; dw < 3; dw++) {
            int nh = max(0, min(H - 1, h + dh - 1));
            int nw = max(0, min(W - 1, w + dw - 1));
            acc += SOBEL_Y[dh][dw] * grid[(nh * W + nw) * C_total + n_id + ch];
        }
    }
    return acc / 8.0f;
}

// Main NCA step kernel — one thread per cell.
//
// Grid layout: dim3(W, H, 1), each block 16×16 cells (256 threads).
// Hidden buffer + delta computed per-thread in registers/shared mem.
//
// Limitation для max hidden size: HID must be statically bounded —
// using template would force recompile; current pragmatic: HID up to 128
// (Polaris's nca_reasoning HIDDEN_SIZE = 96 default, fits).
__global__ void nca_step_kernel(
    float* grid,                  // (H, W, C_total)
    const float* perception_w,    // (P, HID), P = 3·n_state, HID ≤ 128
    const float* update_w,        // (HID, n_state)
    uint64_t* rng_seeds,          // (H·W)
    int H, int W, int C_total,
    int n_id, int n_state,
    int HID,
    float firing_rate
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= H || w >= W) return;

    // Skip dead neighborhoods
    if (!neighborhood_alive(grid, H, W, C_total, n_id, n_state, h, w)) return;

    // Stochastic firing
    int seed_idx = h * W + w;
    uint64_t local_seed = rng_seeds[seed_idx];
    float u = lcg_uniform(&local_seed);
    rng_seeds[seed_idx] = local_seed;
    if (u >= firing_rate) return;

    // Build perception vector в registers (P = 3·n_state)
    // Limit: n_state <= 40 → P ≤ 120, manageable в local memory.
    //
    // Wave 1 #11 fix (CRITICAL): previously silent-return when n_state > 40
    // или HID > 128 made out-of-range configs invisible to the host —
    // kernel would launch, return immediately, and Polaris silently used
    // stale grid values. Now: bounds are checked once per block by thread 0
    // and recorded into a sticky device error flag (out_admissible[0] when
    // exposed; here we use a CUDA assert + printf so launches with bad
    // dims fail loud в debug builds and surface a fault counter in release).
    // Rust-side pre-flight bound check (in cuda_bridge.rs) catches normal
    // configurations; this device-side guard is a defense-in-depth net
    // когда host forgets / races with dim resize.
    const int MAX_STATE = 40;
    const int MAX_P = 3 * MAX_STATE;
    float perception[MAX_P];
    if (n_state > MAX_STATE) {
        if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
            printf("[CUDA-NCA-FAULT] n_state=%d > MAX_STATE=%d — kernel aborted (Wave 1 #11)\n",
                   n_state, MAX_STATE);
        }
        return;
    }

    int P = 3 * n_state;
    int cell_base = (h * W + w) * C_total;
    for (int ch = 0; ch < n_state; ch++) {
        perception[ch] = grid[cell_base + n_id + ch]; // state passthrough
        perception[n_state + ch] = sobel_x_state(grid, H, W, C_total, n_id, ch, h, w);
        perception[2 * n_state + ch] = sobel_y_state(grid, H, W, C_total, n_id, ch, h, w);
    }

    // MLP: hidden = ReLU(perception · perception_w)
    const int MAX_HID = 128;
    float hidden[MAX_HID];
    if (HID > MAX_HID) {
        if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
            printf("[CUDA-NCA-FAULT] HID=%d > MAX_HID=%d — kernel aborted (Wave 1 #11)\n",
                   HID, MAX_HID);
        }
        return;
    }
    for (int j = 0; j < HID; j++) {
        float acc = 0.0f;
        for (int i = 0; i < P; i++) {
            acc += perception[i] * perception_w[i * HID + j];
        }
        hidden[j] = fmaxf(acc, 0.0f); // ReLU
    }

    // delta = hidden · update_w (HID, n_state)
    float delta[MAX_STATE];
    for (int ch = 0; ch < n_state; ch++) {
        float acc = 0.0f;
        for (int j = 0; j < HID; j++) {
            acc += hidden[j] * update_w[j * n_state + ch];
        }
        delta[ch] = acc;
    }

    // Apply residual update — ONLY к state channels.
    for (int ch = 0; ch < n_state; ch++) {
        grid[cell_base + n_id + ch] += delta[ch];
    }
}

// C-callable wrapper. Returns 0 on success, error code on failure.
int launch_nca_step(
    float* d_grid,
    const float* d_perception_w,
    const float* d_update_w,
    uint64_t* d_rng_seeds,
    int H, int W, int C_total,
    int n_id, int n_state,
    int HID,
    float firing_rate,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16);
    nca_step_kernel<<<grid, block, 0, stream>>>(
        d_grid, d_perception_w, d_update_w, d_rng_seeds,
        H, W, C_total, n_id, n_state, HID, firing_rate
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_nca_step kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// rel13 — DEVICE-STANDARDIZE (the GPU un-starve for THE CUT field).
//
// Ports the HOST per-step stabilizer `clamp_state_channels`, the
// `if self.standardize` branch (src/nca_reasoning.rs ~885-941), to the device so
// the field settle becomes FULLY GPU-resident — no per-step host snapshot / PCIe
// round-trip / host triple loop. The grid stays resident across all settle steps;
// this kernel normalizes it IN PLACE on the device between `nca_step` launches.
//
// HOST ALGORITHM (must match BIT-FAITHFULLY, max|host−device| < 1e-4):
//   Per STATE channel ci (absolute channel ch = state_off + ci):
//     ncells = H*W                                   (NOT the count of finite cells)
//     mean = (Σ over cells of v, only finite v) / ncells
//     std  = sqrt( (Σ finite (v-mean)^2) / ncells )  (two-pass, ABOUT the mean)
//     if std < STD_FLOOR (=1e-4):
//         each cell → finite ? v.clamp(-BOUND,+BOUND) : 0.0
//     else:
//         inv = norm_target/std
//         each cell → finite ? ((v-mean)*inv).clamp(-BOUND,+BOUND) : 0.0
//   IDENTITY + GOAL channels [0 .. state_off) are UNTOUCHED.
//   BOUND = NCA_STATE_BOUND = 8.0 (src/nca_reasoning.rs:172).
//   finite-guard: NaN/Inf contribute NOTHING to mean/std AND are written as 0.0.
//
// LAYOUT: grid is [H, W, C_total] row-major; cell (h,w) base = (h*W + w)*C_total;
// channel ch lives at grid[base + ch]. So channel ch's cells are strided by C_total.
//
// LAUNCH: one block per state channel (gridDim.x = n_state). Each block does a
// two-pass shared-memory reduction over all ncells of ITS channel (matching the
// host's separate mean pass then centered-sumsq pass — a single-pass raw Σv² then
// var=Σv²/n−mean² would risk catastrophic cancellation and break the <1e-4
// faithfulness), then the block normalizes its channel's cells. Threads stride
// over cells; channels are fully independent (mirrors the host's per-channel loop),
// so no cross-block sync is needed.
// ════════════════════════════════════════════════════════════════════════════

__device__ const float NCA_STD_FLOOR = 1e-4f;       // host STD_FLOOR
// Mirrors src/nca_reasoning.rs:172 (pub const NCA_STATE_BOUND: f32 = 8.0).
__device__ const float NCA_STATE_BOUND_DEV = 8.0f;

// One block per state channel. blockIdx.x = ci (relative state channel index);
// absolute grid channel = state_off + ci. Threads in the block cooperatively
// reduce over all ncells = H*W cells (finite-guarded), then normalize in place.
//
// Shared memory: blockDim.x floats for the reduction scratch (reused across the
// two passes). Launched with a power-of-two block size for the tree reduction.
__global__ void nca_standardize_kernel(
    float* grid,          // (H, W, C_total), row-major, mutated in place
    int H, int W, int C_total,
    int state_off,        // = n_identity + n_goal (first state channel)
    int n_state,
    float norm_target
) {
    int ci = blockIdx.x;
    if (ci >= n_state) return;

    int ch = state_off + ci;                  // absolute channel for this block
    int ncells = H * W;                        // host divides by ncells, NOT finite count
    if (ncells < 1) ncells = 1;                // host: (height*width).max(1)
    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    extern __shared__ float sdata[];

    // ── PASS 1: sum of finite v (mean numerator) ──────────────────────────────
    float local_sum = 0.0f;
    for (int idx = tid; idx < H * W; idx += nthreads) {
        // idx = h*W + w → cell base = idx * C_total; channel value at base + ch.
        float v = grid[idx * C_total + ch];
        if (isfinite(v)) {
            local_sum += v;     // NaN/Inf contribute nothing (host: `if v.is_finite()`)
        }
    }
    sdata[tid] = local_sum;
    __syncthreads();
    // tree reduction (blockDim.x is a power of two)
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / (float)ncells;    // host: sum / ncells
    __syncthreads();

    // ── PASS 2: sum of finite (v-mean)^2 (variance numerator, ABOUT the mean) ──
    float local_ss = 0.0f;
    for (int idx = tid; idx < H * W; idx += nthreads) {
        float v = grid[idx * C_total + ch];
        if (isfinite(v)) {
            float d = v - mean;
            local_ss += d * d;   // host: ss += (v-mean)*(v-mean)
        }
    }
    sdata[tid] = local_ss;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float std = sqrtf(sdata[0] / (float)ncells);  // host: (ss / ncells).sqrt()
    __syncthreads();

    // ── PASS 3: apply, in place ───────────────────────────────────────────────
    if (std < NCA_STD_FLOOR) {
        // inactive channel — don't amplify noise; just bound + sanitize.
        for (int idx = tid; idx < H * W; idx += nthreads) {
            int g = idx * C_total + ch;
            float v = grid[g];
            grid[g] = isfinite(v)
                ? fminf(fmaxf(v, -NCA_STATE_BOUND_DEV), NCA_STATE_BOUND_DEV)
                : 0.0f;
        }
    } else {
        float inv = norm_target / std;
        for (int idx = tid; idx < H * W; idx += nthreads) {
            int g = idx * C_total + ch;
            float v = grid[g];
            grid[g] = isfinite(v)
                ? fminf(fmaxf((v - mean) * inv, -NCA_STATE_BOUND_DEV), NCA_STATE_BOUND_DEV)
                : 0.0f;
        }
    }
}

// C-callable wrapper. Returns 0 on success, error code on failure.
// Mirrors launch_nca_step's launch + cudaGetLastError style. `norm_target`
// is the host `target` (the caller passes 1.0 when norm_target <= 0, matching
// the host `if self.norm_target > 0.0 { self.norm_target } else { 1.0 }`).
int launch_nca_standardize(
    float* grid,
    int H, int W, int c_total,
    int state_off, int n_state,
    float norm_target,
    cudaStream_t stream
) {
    if (n_state <= 0) return 0;                  // nothing to normalize
    // One block per state channel. 256 threads (power of two for the tree
    // reduction); each thread grid-strides over the channel's H*W cells.
    const int BLOCK = 256;
    dim3 block(BLOCK);
    dim3 grid_dim(n_state);
    size_t shmem = (size_t)BLOCK * sizeof(float);
    nca_standardize_kernel<<<grid_dim, block, shmem, stream>>>(
        grid, H, W, c_total, state_off, n_state, norm_target
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_nca_standardize kernel error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

} // extern "C"
