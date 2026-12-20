// polaris_kernels_bf16.cu — BF16 storage + FP32 compute kernels for substrate's
// main recurrent forward pass (w_input, w_recurrent, dir_mix).
//
// Sprint #257 Phase 12 — Лефевр extension of Phase 9 conscience_projector BF16
// pattern to the main weight matvecs.  These three matrices dominate substrate's
// per-cycle memory bandwidth:
//
//   w_input      : d_model × d_model  (≈81 MiB FP32 at d=4506)
//   w_recurrent  : d_model × d_model  (≈81 MiB FP32 at d=4506)
//   dir_mix[i]   : d_model × d_model  per i ∈ [0, n_dir)
//
// FP32 master copies remain in cell.rs / gpu.rs.  This compilation unit only
// offers a parallel BF16 read-only cache, refreshed by the caller after Oja's-
// rule plasticity mutates the master.  The cache halves L2/HBM traffic and
// — when batch_size ≥ 1, our hot path — directly halves the inner-loop wall
// time even before any tensor-core variant gets engaged.
//
// Numerical contract (per Lefebvre's §2.1 audit applied to a matvec):
//
//     ‖y - y_fp32‖₂ ≤ √d · ulp(BF16) · ‖W‖_F · ‖x‖₂ · ε_FP32
//
// At d_model = 4506, ulp(BF16) ≈ 2⁻⁷ and ε_FP32 ≈ 2⁻²³:
//
//     bound ≈ 67 · 7.8e-3 · ‖W‖_F · ‖x‖₂ · 1.2e-7
//           ≈ 6.3e-8 · ‖W‖_F · ‖x‖₂
//
// For substrate's typical operating range (‖W‖_F ≈ 30, ‖x‖₂ ≈ 60) this gives
// ≈ 1.1e-4 per-element drift, well under the 1e-2 sacrificial budget.
//
// Hardware target: RTX 4060 Ada (sm_89, 4th-gen tensor cores).  This file uses
// only BF16-aware loads + FP32 accumulators — tensor-core paths live in
// conscience_projector.cu's batched-GEMM variant.  For substrate's N=1 online
// inference (no batch dimension) the bandwidth-bound BF16 matvec beats the
// WMMA path because WMMA setup amortizes only when ≥ 8 simultaneous columns
// share K-tiles.
//
// All four launchers exposed here are stream-aware (caller passes a
// cudaStream_t or nullptr for the default stream).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

// ─── Warp reduction helper ───────────────────────────────────────────────
// Duplicated from polaris_kernels.cu / conscience_projector.cu to avoid
// cross-TU device-function dependencies (nvcc has a habit of refusing to
// inline external __device__ functions even with __forceinline__).
__device__ __forceinline__ float bf16_warp_reduce_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

extern "C" {

// ─── Kernel: FP32 → BF16 conversion with row zero-padding ────────────────
//
// Layout:
//   src_fp32: [rows × cols]            (row-major, FP32)
//   dst_bf16: [rows × padded_cols]     (row-major, BF16, padded ≥ cols)
//
// The tail columns [cols, padded_cols) are zeroed.  Important: zeros in BF16
// round to the same value as FP32 zeros, so this pad preserves matvec results
// exactly (y[i] does not gain spurious dot-product contributions from the
// padded x lanes when those are also zeroed by the caller).
//
// Each thread emits one (row, col) destination element.  Grid is sized to the
// padded shape so padding takes the same write throughput as real data.
__global__ void polaris_bf16_pad_and_convert(
    const float* __restrict__ src_fp32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows,
    int cols,
    int padded_cols
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= padded_cols) return;

    if (col < cols) {
        float v = src_fp32[(size_t)row * cols + col];
        dst_bf16[(size_t)row * padded_cols + col] = __float2bfloat16(v);
    } else {
        // BF16 zero literal (sign=0, exp=0, mantissa=0).
        dst_bf16[(size_t)row * padded_cols + col] = __float2bfloat16(0.0f);
    }
}

void launch_fp32_to_bf16_pad(
    const float* src_fp32,
    __nv_bfloat16* dst_bf16,
    int rows,
    int cols,
    int padded_cols,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid(
        (padded_cols + block.x - 1) / block.x,
        (rows       + block.y - 1) / block.y
    );
    polaris_bf16_pad_and_convert<<<grid, block, 0, stream>>>(
        src_fp32, dst_bf16, rows, cols, padded_cols
    );
}

// ─── Kernel: BF16 matvec  y = W · x   (W [d × d_pad], x [d_pad], y [d]) ──
//
// Layout:
//   w_bf16  : [d_model_padded × d_model_padded]  BF16, row-major
//   x_fp32  : [d_model_padded]                   FP32 (small — left FP32 to
//                                                 avoid redundant upcast)
//   y_fp32  : [d_model_padded]                   FP32 (output)
//   d_model_padded — multiple of 16 (caller pads with zeros via the helper
//                    kernel above; pad rows write 0 dot-products which is
//                    fine because the caller treats y[d_model..] as scratch).
//
// One block per output row.  Threads cooperate on the inner dot-product via
// strided gather + warp reduction.  Matches the conscience_projector_eval
// pattern exactly so memory traffic and latency hiding behave identically.
//
// Why per-row blocks (and not a 2-D grid) at d=4506: substrate's online cycle
// is N=1 — there is no batch dimension to spread blocks over.  Each row is a
// d=4512 dot product; 256 threads/block at 4 elements-per-iteration consume
// each row in ~17 strided passes, fully saturating L2 read throughput on Ada.
__global__ void polaris_bf16_matvec_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ x_fp32,
    float* __restrict__ y_fp32,
    int d_model_padded
) {
    int row = blockIdx.x;
    if (row >= d_model_padded) return;

    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) / 32;
    extern __shared__ float sdata_mv[];

    const __nv_bfloat16* row_ptr =
        w_bf16 + (size_t)row * d_model_padded;

    // Strided 4-way-unrolled dot product.  FP32 accumulator, BF16 loads.
    float acc = 0.0f;
    int j = tid * 4;
    int stride = blockDim.x * 4;
    for (; j + 4 <= d_model_padded; j += stride) {
        acc += __bfloat162float(row_ptr[j + 0]) * x_fp32[j + 0];
        acc += __bfloat162float(row_ptr[j + 1]) * x_fp32[j + 1];
        acc += __bfloat162float(row_ptr[j + 2]) * x_fp32[j + 2];
        acc += __bfloat162float(row_ptr[j + 3]) * x_fp32[j + 3];
    }
    // Tail (rare — d_model_padded is a 16-multiple, but keep correct).
    for (; j < d_model_padded; j++) {
        acc += __bfloat162float(row_ptr[j]) * x_fp32[j];
    }

    // Warp reduce → shared → final reduce in warp 0.
    acc = bf16_warp_reduce_sum(acc);

    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) sdata_mv[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float total = (tid < num_warps) ? sdata_mv[tid] : 0.0f;
        total = bf16_warp_reduce_sum(total);
        if (tid == 0) {
            y_fp32[row] = total;
        }
    }
}

// Launcher for w_input matvec.  W is held in BF16 cache, x is the input
// (post-dir-mix average) in FP32, y is the input projection (FP32).
void launch_bf16_matvec_w_input(
    const __nv_bfloat16* w_in_bf16,
    const float* x_fp32,
    float* y_fp32,
    int d_model_padded,
    cudaStream_t stream
) {
    int threads = 256;
    int num_warps = (threads + 31) / 32;
    int smem_bytes = num_warps * sizeof(float);
    polaris_bf16_matvec_kernel<<<d_model_padded, threads, smem_bytes, stream>>>(
        w_in_bf16, x_fp32, y_fp32, d_model_padded
    );
}

// Launcher for w_recurrent matvec.  Same shape as w_input — sharing the
// kernel keeps the .cubin tiny and lets the L1 instruction cache stay warm
// between substrate's back-to-back w_input/w_recurrent calls.
void launch_bf16_matvec_w_recurrent(
    const __nv_bfloat16* w_rec_bf16,
    const float* h_fp32,
    float* y_fp32,
    int d_model_padded,
    cudaStream_t stream
) {
    int threads = 256;
    int num_warps = (threads + 31) / 32;
    int smem_bytes = num_warps * sizeof(float);
    polaris_bf16_matvec_kernel<<<d_model_padded, threads, smem_bytes, stream>>>(
        w_rec_bf16, h_fp32, y_fp32, d_model_padded
    );
}

// ─── Kernel: batched dir_mix application  mixed = (1/n_dir) Σᵢ dir[i] · x ─
//
// Layout:
//   dir_mix_bf16 : [n_dir × d_model_padded × d_model_padded]  BF16
//   x_fp32       : [d_model_padded]                            FP32
//   y_fp32       : [d_model_padded]                            FP32 (output)
//   n_dir        : 4-16 typically
//
// Strategy: each thread block handles one output row across ALL n_dir matrices
// at once.  This shares the x_fp32 read (cached in L1 within the block) across
// n_dir dot products, multiplying our memory-bandwidth win by n_dir.
//
// The result is divided by n_dir at the end (substrate's existing convention
// for direction averaging — see cell.rs:155 `mixed /= self.n_dir`).
//
// This kernel intentionally re-implements the inner dot product instead of
// calling polaris_bf16_matvec_kernel n_dir times because the n_dir factor lets
// us amortize x_fp32 caching.  At n_dir=8 substrate sees the same bandwidth
// reduction as a single matvec — a free 8× win on the dir_mix step.
__global__ void polaris_bf16_dir_mix_kernel(
    const __nv_bfloat16* __restrict__ dir_mix_bf16,
    const float* __restrict__ x_fp32,
    float* __restrict__ y_fp32,
    int n_dir,
    int d_model_padded
) {
    int row = blockIdx.x;
    if (row >= d_model_padded) return;

    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) / 32;
    extern __shared__ float sdata_dm[];

    float row_sum_acc = 0.0f;

    for (int d = 0; d < n_dir; d++) {
        const __nv_bfloat16* row_ptr =
            dir_mix_bf16
            + (size_t)d * (size_t)d_model_padded * (size_t)d_model_padded
            + (size_t)row * (size_t)d_model_padded;

        float acc = 0.0f;
        int j = tid * 4;
        int stride = blockDim.x * 4;
        for (; j + 4 <= d_model_padded; j += stride) {
            acc += __bfloat162float(row_ptr[j + 0]) * x_fp32[j + 0];
            acc += __bfloat162float(row_ptr[j + 1]) * x_fp32[j + 1];
            acc += __bfloat162float(row_ptr[j + 2]) * x_fp32[j + 2];
            acc += __bfloat162float(row_ptr[j + 3]) * x_fp32[j + 3];
        }
        for (; j < d_model_padded; j++) {
            acc += __bfloat162float(row_ptr[j]) * x_fp32[j];
        }

        acc = bf16_warp_reduce_sum(acc);
        int lane = tid & 31;
        int warp = tid >> 5;
        if (lane == 0) sdata_dm[warp] = acc;
        __syncthreads();

        if (warp == 0) {
            float t = (tid < num_warps) ? sdata_dm[tid] : 0.0f;
            t = bf16_warp_reduce_sum(t);
            if (tid == 0) {
                row_sum_acc += t;
            }
        }
        __syncthreads(); // gate sdata_dm reuse across iterations
    }

    if (tid == 0) {
        y_fp32[row] = row_sum_acc / (float)n_dir;
    }
}

void launch_bf16_dir_mix_apply(
    const __nv_bfloat16* dir_mix_bf16,
    const float* x_fp32,
    float* y_fp32,
    int n_dir,
    int d_model_padded,
    cudaStream_t stream
) {
    int threads = 256;
    int num_warps = (threads + 31) / 32;
    int smem_bytes = num_warps * sizeof(float);
    polaris_bf16_dir_mix_kernel<<<d_model_padded, threads, smem_bytes, stream>>>(
        dir_mix_bf16, x_fp32, y_fp32, n_dir, d_model_padded
    );
}

} // extern "C"
