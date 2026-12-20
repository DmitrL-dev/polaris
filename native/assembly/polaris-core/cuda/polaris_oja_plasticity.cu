// polaris_oja_plasticity.cu — Sprint #12.1 PTX-rest / Oja's rule GPU plasticity
//
// === Положение ===
//
// Korchagin's `polaris_full_forward.cu` (Phase 12 fused forward) covers только
// substrate's recurrent forward portion. Oja's rule plasticity update —
// normalized Hebbian outer product `w += lr · (h ⊗ x − h² ⊗ w)` —
// remained CPU-bound в `cell.rs::apply_plasticity` / `cell.rs::clapp_step`.
//
// Без этого kernel substrate's plasticity flow is:
//   1. GPU forward (Korchagin)      — h на устройстве
//   2. cudaMemcpy(h → host)         — 18 KB × cycle (~5 µs PCIe)
//   3. ndarray outer product on CPU — 81 MB DRAM at d=4506 (~7 ms !!)
//   4. cudaMemcpy(W → device)       — 81 MB H2D (~330 µs)
//
// This kernel eliminates Steps 2-4 by computing the Oja update в-месте
// on device weights. Outer product becomes 24 SMs × 256 threads tiled
// write; decay term reads original W stripe and applies normalization.
//
// === Algorithm (Oja's rule normalized form) ===
//
//   ΔW[i, j] = lr · h[i] · (x[j] − h[i] · W[i, j])
//            = lr · (h[i] · x[j] − h[i]² · W[i, j])
//
//   W[i, j] += ΔW[i, j]   (optionally gated by myelin mask)
//
// Equivalent к the CPU implementation в cell.rs::apply_plasticity:
//
//   let outer  = y_col.dot(&x_row);                    // (d_out, d_in)
//   let decay  = &y_sq_col * &self.w_input;            // (d_out, d_in)
//   let delta  = (outer - decay) * lr;                 // (d_out, d_in)
//   self.w_input += delta * mask;
//
// At d_out = d_in = 4506, this is 81 MB of weight read+write — perfectly
// bandwidth-bound. RTX 4060 Ada peak DRAM BW 272 GB/s → theoretical floor
// 2 × 81 MB / 272 GB/s = 600 µs.  CPU baseline measures ~7-8 ms,
// so we target ~10× speedup ignoring kernel-launch overhead.
//
// === Hardware (RTX 4060 Ada, sm_89) ===
//   • 24 SMs, 32 KB L1 cache per SM, 32 MB L2, 8 GB HBM @ 272 GB/s
//   • Tile size 16×16 → 256 threads/block (one warp per row, 8 warps)
//   • __launch_bounds__(256, 2) — instructs nvcc to pack 2 blocks/SM,
//     keeping register pressure bounded (Lefebvre §4.1 BF16 contract).
//
// === Numerical contract ===
// FP32 accumulator in all variants. BF16 storage variant downcasts only
// for the final `W[i,j] +=` write-back. Decay term `h² · W` reads BF16
// upcasted to FP32 first (matches polaris_kernels_bf16.cu pattern).
//
// — PTX-rest scientist (Sprint #12.1)
// — Style: matches polaris_full_forward.cu and polaris_kernels_bf16.cu

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

// ═══════════════════════════════════════════════════════════════════════════
//  Tunable constants
// ═══════════════════════════════════════════════════════════════════════════

// 16×16 tile = 256 threads. Each thread writes one element of W.
// Block (16, 16) maps (row_in_tile, col_in_tile) → (i, j).
#define OJA_TILE_DIM 16
#define OJA_THREADS_PER_BLOCK (OJA_TILE_DIM * OJA_TILE_DIM)

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 1: Oja outer-product update, FP32 storage
// ═══════════════════════════════════════════════════════════════════════════
//
// Grid:   gridDim = (ceil(d_in/16), ceil(d_out/16))
// Block:  blockDim = (16, 16)
//
// Tile load:
//   s_h  [16]  — d_out rows for current row-tile
//   s_x  [16]  — d_in cols for current col-tile
//   These are tiny (16 floats each), so they live в shared memory and
//   are loaded cooperatively by the first warp of the block.
//
// Each thread independently computes its (i, j) delta. No cross-thread
// reduction needed — outer product is element-wise after the rank-1 fan-out.

__global__ __launch_bounds__(OJA_THREADS_PER_BLOCK, 2)
void polaris_oja_outer_update_fp32(
    float* __restrict__ w,           // [d_out, d_in], row-major
    const float* __restrict__ h,     // [d_out]
    const float* __restrict__ x,     // [d_in]
    float lr,
    float decay,
    int d_out,
    int d_in
) {
    __shared__ float s_h[OJA_TILE_DIM];
    __shared__ float s_x[OJA_TILE_DIM];

    int tile_row = blockIdx.y * OJA_TILE_DIM;
    int tile_col = blockIdx.x * OJA_TILE_DIM;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int tid = ty * OJA_TILE_DIM + tx;

    // Cooperative tile load — first 16 threads each fetch one element.
    if (tid < OJA_TILE_DIM) {
        int row_idx = tile_row + tid;
        int col_idx = tile_col + tid;
        s_h[tid] = (row_idx < d_out) ? h[row_idx] : 0.0f;
        s_x[tid] = (col_idx < d_in)  ? x[col_idx] : 0.0f;
    }
    __syncthreads();

    int row = tile_row + ty;
    int col = tile_col + tx;
    if (row >= d_out || col >= d_in) return;

    // Oja's normalized rule: ΔW = lr · h · (x − h · W)
    //                          = lr · (h · x − h² · W)
    // `decay` scalar acts as bonus weight-decay (often 0 in CPU baseline).
    float h_i  = s_h[ty];
    float x_j  = s_x[tx];
    size_t idx = (size_t)row * d_in + col;
    float w_ij = w[idx];

    float outer    = h_i * x_j;
    float oja_dec  = h_i * h_i * w_ij;
    float delta    = lr * (outer - oja_dec) - decay * w_ij;

    w[idx] = w_ij + delta;
}

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 2: Oja outer-product update, BF16 storage (Lefebvre-compatible)
// ═══════════════════════════════════════════════════════════════════════════
//
// Storage layout matches `polaris_kernels_bf16.cu`: each W element is a
// 2-byte `__nv_bfloat16`. Read upcasts to FP32, write downcasts. Bandwidth
// halved versus FP32 storage; numerical drift bounded by Lefebvre §3.2.
//
// h, x stay FP32 because they're tiny (`d` floats) and reused widely.

__global__ __launch_bounds__(OJA_THREADS_PER_BLOCK, 2)
void polaris_oja_outer_update_bf16(
    __nv_bfloat16* __restrict__ w_bf16,    // [d_out, d_in], row-major
    const float* __restrict__ h,           // [d_out] FP32
    const float* __restrict__ x,           // [d_in]  FP32
    float lr,
    float decay,
    int d_out,
    int d_in
) {
    __shared__ float s_h[OJA_TILE_DIM];
    __shared__ float s_x[OJA_TILE_DIM];

    int tile_row = blockIdx.y * OJA_TILE_DIM;
    int tile_col = blockIdx.x * OJA_TILE_DIM;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int tid = ty * OJA_TILE_DIM + tx;

    if (tid < OJA_TILE_DIM) {
        int row_idx = tile_row + tid;
        int col_idx = tile_col + tid;
        s_h[tid] = (row_idx < d_out) ? h[row_idx] : 0.0f;
        s_x[tid] = (col_idx < d_in)  ? x[col_idx] : 0.0f;
    }
    __syncthreads();

    int row = tile_row + ty;
    int col = tile_col + tx;
    if (row >= d_out || col >= d_in) return;

    float h_i = s_h[ty];
    float x_j = s_x[tx];
    size_t idx = (size_t)row * d_in + col;
    float w_ij = __bfloat162float(w_bf16[idx]);

    float outer    = h_i * x_j;
    float oja_dec  = h_i * h_i * w_ij;
    float delta    = lr * (outer - oja_dec) - decay * w_ij;

    w_bf16[idx] = __float2bfloat16(w_ij + delta);
}

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 3 (optional): myelin-masked variant
// ═══════════════════════════════════════════════════════════════════════════
//
// cell.rs::apply_plasticity gates the delta by `mask = if myelin<0.5 then 1 else 0`.
// This kernel includes the mask read so callers don't need a follow-up
// element-wise multiply pass.

__global__ __launch_bounds__(OJA_THREADS_PER_BLOCK, 2)
void polaris_oja_outer_update_fp32_masked(
    float* __restrict__ w,
    const float* __restrict__ h,
    const float* __restrict__ x,
    const float* __restrict__ myelin,       // [d_out, d_in]
    float lr,
    float decay,
    float myelin_threshold,
    int d_out,
    int d_in
) {
    __shared__ float s_h[OJA_TILE_DIM];
    __shared__ float s_x[OJA_TILE_DIM];

    int tile_row = blockIdx.y * OJA_TILE_DIM;
    int tile_col = blockIdx.x * OJA_TILE_DIM;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int tid = ty * OJA_TILE_DIM + tx;

    if (tid < OJA_TILE_DIM) {
        int row_idx = tile_row + tid;
        int col_idx = tile_col + tid;
        s_h[tid] = (row_idx < d_out) ? h[row_idx] : 0.0f;
        s_x[tid] = (col_idx < d_in)  ? x[col_idx] : 0.0f;
    }
    __syncthreads();

    int row = tile_row + ty;
    int col = tile_col + tx;
    if (row >= d_out || col >= d_in) return;

    size_t idx = (size_t)row * d_in + col;
    float my   = myelin[idx];
    if (my >= myelin_threshold) return;     // myelinated → no plasticity

    float h_i  = s_h[ty];
    float x_j  = s_x[tx];
    float w_ij = w[idx];

    float outer    = h_i * x_j;
    float oja_dec  = h_i * h_i * w_ij;
    float delta    = lr * (outer - oja_dec) - decay * w_ij;

    w[idx] = w_ij + delta;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Host launchers — extern "C" for Rust FFI
// ═══════════════════════════════════════════════════════════════════════════

extern "C" {

// Returns 0 on success, 1 on invalid args, 2 on launch error.
int launch_oja_outer_product_update(
    float* w,
    const float* h,
    const float* x,
    float lr,
    float decay,
    int d_in,
    int d_out,
    cudaStream_t stream
) {
    if (!w || !h || !x || d_in <= 0 || d_out <= 0) return 1;
    dim3 block(OJA_TILE_DIM, OJA_TILE_DIM, 1);
    dim3 grid(
        (unsigned)((d_in + OJA_TILE_DIM - 1) / OJA_TILE_DIM),
        (unsigned)((d_out + OJA_TILE_DIM - 1) / OJA_TILE_DIM),
        1u
    );
    polaris_oja_outer_update_fp32<<<grid, block, 0, stream>>>(
        w, h, x, lr, decay, d_out, d_in
    );
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : 2;
}

int launch_oja_outer_product_update_bf16(
    void* w_bf16,
    const float* h,
    const float* x,
    float lr,
    float decay,
    int d_in,
    int d_out,
    cudaStream_t stream
) {
    if (!w_bf16 || !h || !x || d_in <= 0 || d_out <= 0) return 1;
    dim3 block(OJA_TILE_DIM, OJA_TILE_DIM, 1);
    dim3 grid(
        (unsigned)((d_in + OJA_TILE_DIM - 1) / OJA_TILE_DIM),
        (unsigned)((d_out + OJA_TILE_DIM - 1) / OJA_TILE_DIM),
        1u
    );
    polaris_oja_outer_update_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(w_bf16),
        h, x, lr, decay, d_out, d_in
    );
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : 2;
}

int launch_oja_outer_product_update_masked(
    float* w,
    const float* h,
    const float* x,
    const float* myelin,
    float lr,
    float decay,
    float myelin_threshold,
    int d_in,
    int d_out,
    cudaStream_t stream
) {
    if (!w || !h || !x || !myelin || d_in <= 0 || d_out <= 0) return 1;
    dim3 block(OJA_TILE_DIM, OJA_TILE_DIM, 1);
    dim3 grid(
        (unsigned)((d_in + OJA_TILE_DIM - 1) / OJA_TILE_DIM),
        (unsigned)((d_out + OJA_TILE_DIM - 1) / OJA_TILE_DIM),
        1u
    );
    polaris_oja_outer_update_fp32_masked<<<grid, block, 0, stream>>>(
        w, h, x, myelin, lr, decay, myelin_threshold, d_out, d_in
    );
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : 2;
}

} // extern "C"
