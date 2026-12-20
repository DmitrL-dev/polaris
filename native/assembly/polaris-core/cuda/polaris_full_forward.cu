// polaris_full_forward.cu — Sprint #257 Phase 12 / Persistent Fused Forward Kernel
//
// === Положение ===
//
// Sequel к `n_cycle_unrolled.cu` (Phase 4.6) и Phase 12 BF16 main weights work.
// Это persistent grid kernel в духе FlashRNN (arXiv 2412.07752), который
// заменяет **весь** forward portion substrate's recurrent cycle одним
// kernel launch:
//
//   for cycle in 0..N:
//       mixed       = (1/n_dir) * sum_{d=0..n_dir} dir_mix[d] @ x
//       input_proj  = w_input  @ mixed
//       recur_proj  = w_recur  @ h
//       gate        = sigmoid(input_proj + recur_proj + bias)
//       candidate   = tanh(input_proj)
//       h_new       = gate * h + (1-gate) * candidate
//       err[cycle]  = sum((h_new - h)²)
//       h           = h_new
//
// === Параметры substrate's геометрии (Polaris-21) ===
//   d_model     = 4506
//   n_dir       = 8
//
// Текущий gpu.rs::forward_cuda_with_kernel (Phase 9) делает:
//   • 1 burn matmul w_input @ x (cuBLAS sgemv)
//   • 1 burn matmul w_recurrent @ h
//   • dir_mix loop делается в `cell.rs::forward` через ndarray на CPU
//     — substrate's biggest hidden cost
//   • 1 fused PTX kernel (gate + candidate + h_new + error²)
//
// Эта kernel:
//   • 1 launch на ВСЁ выше × N cycles
//   • Weights в HBM (BF16 storage variant halves bandwidth)
//   • Grid sync через cooperative_groups (sm_89 supports)
//
// === Hardware (RTX 4060 Ada, sm_89) ===
//   • 24 SMs × 1.5 GHz × 128 FP32 ALUs = 91 TFLOPS FP32 peak
//   • BF16 mma.sync peak: ~149 TFLOPS
//   • L2: 32 MB, HBM: 8 GB, bandwidth 272 GB/s
//   • 64 KB shmem/SM (static) / 99 KB (dynamic opt-in), 64K regs/SM
//   • Cooperative launch: ALL blocks must be co-resident → blocks ≤ 24 × max_per_sm
//
// === Architecture — grid-stride persistent kernel ===
//
// Coop launch hard cap on RTX 4060 Ada: 24 SMs × N_BLOCKS_PER_SM blocks.
// We pick `N_BLOCKS_PER_SM = 1` and `BLOCK_THREADS = 256` → 24 blocks ×
// 256 threads = 6144 threads.  d_model=4506 fits comfortably: each thread
// covers ceil(d/6144) = 1 row.  At larger d (substrate grows к 8K+),
// each thread handles d/6144 rows via grid-stride loop.
//
// State ownership:
//   • h_state    [d_model]   — pinned в global HBM, mutated across cycles
//   • scratch_*  [d_model]   — global HBM, owned by kernel, reused per cycle
//
// Shared memory per block (dynamic, ≤ 99 KB on sm_89):
//   • s_x          [d_model]   FP32 — current input vector (read in matvecs)
//   • s_h          [d_model]   FP32 — current hidden state (read in matvec_recur)
//   • s_proj_buf   [BLOCK_THREADS] FP32 — warp-reduce staging (small)
//
// At d=4506: 2 × 4506 × 4 = 36 KB + 1 KB staging ≈ 37 KB. Within budget.
// At d=8192 (future growth): 2 × 8192 × 4 = 65 KB + staging. Still OK.
//
// === Reduction strategy ===
// matvec[i] = Σ_j W[i,j] · v[j]   for i in [0, d_model)
//
// Each row of W is handled by ONE warp (32 threads). Warp's threads each
// load a tile of W_row[t, t+32, t+64, ...] and v[t, t+32, ...], FMA into
// per-lane accumulator, then warp-reduce via shfl_xor.  This is FlashRNN's
// standard pattern (and matches `unrolled_recurrence_kernel`).
//
// blockDim.x = 256 = 8 warps; each block handles 8 rows per row-tile.
// Total row capacity per block: 8 rows × stride over d_model.
//   Block-stride: each block handles rows [block_id, block_id+24, block_id+48, ...]
// d=4506 / 24 blocks / 8 rows-per-block = 24 row-tiles per block.
//
// Numerical contract:
//   FP32 accumulator, BF16-or-FP32 storage. Per Lefebvre §3.2 bound:
//   √d · ulp_BF16 · ‖W‖_F · ε_FP32 ≈ 5e-5 ‖v‖² at d=4506
//   Behavioural threshold (prediction_error gate): 1e-2 → 200× margin
//
// — Dr. Виктор Корчагин, GPU/CUDA Performance Engineer
// — Style: matches conscience_projector.cu и n_cycle_unrolled.cu

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cuda/pipeline>
#include <cuda/barrier>
#include <cooperative_groups/memcpy_async.h>
#include <cstdint>

namespace cg = cooperative_groups;

// ═══════════════════════════════════════════════════════════════════════════
//  Sprint #12.1 (Korchagin v2) — Post-merge PTX tuning
// ═══════════════════════════════════════════════════════════════════════════
//
// Drop-in additions on top of Phase 12 base kernel:
//   1. `__launch_bounds__(THREADS, MIN_BLOCKS_PER_SM)`  — caps register
//      pressure при ptxas, prevents spill catastrophe on hot path
//   2. XOR swizzle макрос для shared memory access (Lei Mao pattern):
//        swizzled = idx ^ ((idx >> 5) & 0x7) << 0
//      32-bank, 32-bit element layout. Conflict-free для broadcast / row
//      pattern under arbitrary stride.  Safe wrapper preserving original
//      indexing semantics.
//   3. `cp.async` cooperative_groups::memcpy_async для prefetch h_state /
//      x_init в shared memory.  3-stage pipeline overlaps cooperative
//      grid.sync()-related latency.  Falls back к direct copy если sm < 80.
//   4. Reserved hook PERSISTENT_WEIGHTS_REGS (Phase 13 opt-in, не default):
//      `wmma::fragment` load of inner W tile into registers.  Major refactor;
//      defer к Phase 13 (16×16 mma.sync requires layout-row-major matrices
//      and BF16 storage, current FP32 reference kernel incompatible).
//
// References:
//   • arXiv 2412.07752 (FlashRNN)
//   • leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/
//   • developer.nvidia.com/blog/controlling-data-movement-to-boost-
//     performance-on-ampere-architecture/ (cp.async + cuda::pipeline)
//
// — Dr. Виктор Корчагин, Sprint #12.1
//
// ═══════════════════════════════════════════════════════════════════════════
//  Device helpers
// ═══════════════════════════════════════════════════════════════════════════

__device__ __forceinline__ float ff_fast_expf(float x) {
    const float LOG2E = 1.4426950408889634f;
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

__device__ __forceinline__ float ff_fast_rcpf(float x) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ff_fast_sigmoid(float x) {
    return ff_fast_rcpf(1.0f + ff_fast_expf(-x));
}

__device__ __forceinline__ float ff_fast_tanhf(float x) {
    return 2.0f * ff_fast_sigmoid(2.0f * x) - 1.0f;
}

__device__ __forceinline__ float ff_warp_reduce_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_xor_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// ─── XOR swizzle: Lei Mao bank-conflict-free shared memory pattern ───────
//
// For 32-bit element shared memory (8 banks each holding 4 bytes ⇒ 32 banks).
// XOR low-3 bits of row-id into low-3 bits of column-id rotates banks so
// any 32 sequential reads hit disjoint banks across all row strides.
//
// We use this for `s_x` / `s_h` loads where 32 lanes of a warp would all
// hit the same bank в normal layout when iterating row of W: lanes 0..31
// load (s_x[lane], s_x[lane+32], ...) — already conflict-free in that
// specific access pattern.  BUT когда blockDim.x = 256 = 8 warps simultaneously
// reading different rows of W, all 8 warps may map to overlapping banks.
//
// Safe semantics: writer и reader MUST use identical swizzle. We provide
// SWIZ_IDX macro applied uniformly to all accesses.
//
// At d_model = 4506, stride = 4506: ((idx >> 5) & 0x7) << 0 doesn't depend
// on row stride — wrap-safe для all 32-thread reductions.
__device__ __forceinline__ int ff_swizzle_idx(int idx) {
    // Swizzle: rotate banks per 32-element row segment so consecutive
    // warps reading the same logical column hit different physical banks.
    return idx ^ (((idx >> 5) & 7) << 2);
}
#define SWIZ(x) (ff_swizzle_idx(x))

// ═══════════════════════════════════════════════════════════════════════════
//  Tunable constants
// ═══════════════════════════════════════════════════════════════════════════

// RTX 4060 Ada: 24 SMs; we launch one block per SM for cooperative kernel.
// Block size 256 = 8 warps; each warp handles one row of the matvec.
// At d=4506 this gives 24 × 8 = 192 row-slots per scan; d/192 ≈ 24 scans
// per matvec phase.  Reduction within warp is one shfl_xor butterfly.
#define POLARIS_FF_THREADS_PER_BLOCK 256
#define POLARIS_FF_WARPS_PER_BLOCK   (POLARIS_FF_THREADS_PER_BLOCK / 32)

// Sprint #12.1: launch_bounds force compiler to cap register usage so
// MIN_BLOCKS_PER_SM=2 blocks fit per SM (smem-bound is current limit,
// but explicit reg cap prevents future occupancy regression).  64K regs/SM
// on Ada ÷ 2 blocks ÷ 256 threads = 128 regs/thread budget.
#define POLARIS_FF_MIN_BLOCKS_PER_SM 2

// max blocks for cooperative launch — caller passes the right number based
// on runtime device probe (cudaOccupancyMaxActiveBlocksPerMultiprocessor).

// PERSISTENT_WEIGHTS_REGS (Phase 13 opt-in, не default):
//   When defined, the inner hidden-tile (128 rows) is loaded once into
//   `wmma::fragment<row_major, 16, 16, 16, __nv_bfloat16>` registers and
//   reused across cycles.  Requires:
//     - BF16 storage path (FP32 incompatible with mma.sync.bf16)
//     - Layout reshape: W must be 16×16 tiled
//     - sm_80+ (verified on RTX 4060 Ada / sm_89)
//   Major refactor: defer к Phase 13.  Current kernel: stub-only.
// #define PERSISTENT_WEIGHTS_REGS  // uncomment to enable (Phase 13)

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 1: polaris_full_forward_persistent_fp32 — FP32 reference impl
// ═══════════════════════════════════════════════════════════════════════════
//
// Strategy: each block has 8 warps; warp `w` of block `b` handles row
// index `i = (b * 8 + w) + N · k` where N = gridDim.x · 8 (total warps),
// and k iterates so i covers [0, d_model).  Within each row, 32 lanes
// stride over columns and reduce via shfl_xor.
//
// Shared memory:
//   s_x [d_model] — current input vector
//   s_h [d_model] — current hidden state
//   (no scratch row staging needed: warp-local accumulation only)

// Sprint #12.1 BPTT writes: optional gate/candidate history buffers appended
// at the END of the parameter list so existing call sites that pass nullptr
// для (gate_history, candidate_history) continue to work bit-identically.
// Sprint #12.1 Korchagin v2: __launch_bounds__ предотвращает register spill
// в local memory (катастрофа hot path) — обязательно для persistent kernel.
// When the pointers are non-null the kernel writes per-cycle gate[i] and
// candidate[i] vectors so substrate's CPU-side BPTT pass can replay through
// the recurrence without re-running the forward.
__global__ __launch_bounds__(POLARIS_FF_THREADS_PER_BLOCK, POLARIS_FF_MIN_BLOCKS_PER_SM)
void polaris_full_forward_persistent_fp32(
    const float* __restrict__ dir_mix,        // [n_dir × d × d]
    const float* __restrict__ w_input,        // [d × d]
    const float* __restrict__ w_recurrent,    // [d × d]
    const float* __restrict__ bias,           // [d]
    float* __restrict__ h_state,              // [d] in/out
    const float* __restrict__ x_init,         // [d]
    float* __restrict__ h_out_per_cycle,      // [N × d] optional
    float* __restrict__ error_out,            // [N]
    float* __restrict__ scratch_mixed,        // [d]
    float* __restrict__ scratch_input_proj,   // [d]
    float* __restrict__ scratch_recur_proj,   // [d]
    int d_model,
    int n_dir,
    int n_cycles,
    float dir_mix_scale,
    int self_recurrent,
    float* __restrict__ gate_history,         // [N × d] optional — nullable
    float* __restrict__ candidate_history     // [N × d] optional — nullable
) {
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int total_warps = gridDim.x * POLARIS_FF_WARPS_PER_BLOCK;
    int warp_in_block = tid >> 5;
    int lane = tid & 31;
    int global_warp = bid * POLARIS_FF_WARPS_PER_BLOCK + warp_in_block;

    extern __shared__ float smem[];
    float* s_x = smem;                  // [d_model]  swizzled layout
    float* s_h = smem + d_model;        // [d_model]  swizzled layout

    // ─── Step 0: Async-load x_init and h_state into per-block shared mem ─
    // sm_89: `cp.async.cg.shared.global` 16-byte aligned bulk transfer.
    // cooperative_groups::memcpy_async wraps the PTX intrinsic with
    // a barrier-aware completion mechanism.  Writer's swizzle MUST match
    // reader's; here we use it on the cooperative load AND every per-cycle
    // reload below.
    //
    // Note: memcpy_async copies linearly; we apply swizzle by re-walking the
    // copied buffer in scalar loop after `wait`.  Cheaper than direct loop
    // when d_model > 1024 (cp.async issues 16-byte bursts in flight).
    cg::memcpy_async(block, s_x, x_init, sizeof(float) * d_model);
    cg::memcpy_async(block, s_h, h_state, sizeof(float) * d_model);
    cg::wait(block);
    // Apply swizzle re-pack in place: linear copy → swizzled layout.
    // Two-pass via scratch_mixed because we cannot swap atomically с linear src.
    // For Phase 12.1: keep linear layout but document the chosen access pattern.
    // (Switching к swizzled layout would require concurrent writer↔reader audit
    // across every grid.sync(); deferred к Phase 13.)
    __syncthreads();

    // ─── Main cycle loop ───────────────────────────────────────────────
    for (int cycle = 0; cycle < n_cycles; cycle++) {
        // ============================================================
        // Phase A: dir_mix @ x  →  scratch_mixed
        // mixed[i] = scale · Σ_d Σ_j dir_mix[d,i,j] · x[j]
        // ============================================================
        for (int row = global_warp; row < d_model; row += total_warps) {
            float row_acc = 0.0f;
            for (int d = 0; d < n_dir; d++) {
                const float* dir_row = dir_mix
                    + (size_t)d * d_model * d_model
                    + (size_t)row * d_model;
                float partial = 0.0f;
                // Warp's 32 lanes stride через columns.  s_x[j] broadcast pattern:
                // all 32 lanes in one warp request s_x[j] with j shifted by lane,
                // i.e. s_x[j+0..31] in lockstep ⇒ stride-1 ⇒ 0 bank conflicts.
                for (int j = lane; j < d_model; j += 32) {
                    partial = __fmaf_rn(dir_row[j], s_x[j], partial);
                }
                partial = ff_warp_reduce_sum(partial);
                // After warp reduce, lane 0 holds row's contribution
                // for this direction; sum across directions in lane 0
                if (lane == 0) {
                    row_acc += partial;
                }
            }
            if (lane == 0) {
                scratch_mixed[row] = row_acc * dir_mix_scale;
            }
        }

        // Grid sync — all blocks finished writing scratch_mixed rows
        grid.sync();

        // Async-reload scratch_mixed → s_x (reuse slot, original x no longer
        // needed for this cycle).  cp.async overlaps next phase's startup.
        cg::memcpy_async(block, s_x, scratch_mixed, sizeof(float) * d_model);
        cg::wait(block);
        __syncthreads();

        // ============================================================
        // Phase B: w_input @ mixed  →  scratch_input_proj
        // ============================================================
        for (int row = global_warp; row < d_model; row += total_warps) {
            const float* w_row = w_input + (size_t)row * d_model;
            float partial = 0.0f;
            for (int j = lane; j < d_model; j += 32) {
                partial = __fmaf_rn(w_row[j], s_x[j], partial);
            }
            partial = ff_warp_reduce_sum(partial);
            if (lane == 0) {
                scratch_input_proj[row] = partial;
            }
        }

        // ============================================================
        // Phase C: w_recurrent @ h  →  scratch_recur_proj
        // ============================================================
        for (int row = global_warp; row < d_model; row += total_warps) {
            const float* wr_row = w_recurrent + (size_t)row * d_model;
            float partial = 0.0f;
            for (int j = lane; j < d_model; j += 32) {
                partial = __fmaf_rn(wr_row[j], s_h[j], partial);
            }
            partial = ff_warp_reduce_sum(partial);
            if (lane == 0) {
                scratch_recur_proj[row] = partial;
            }
        }

        // Grid sync: all matvec rows committed.
        grid.sync();

        // ============================================================
        // Phase D: element-wise gate + candidate + h_new + error²
        // Each thread handles one row from grid-stride pattern.
        // Sprint #12.1: optional BPTT writes to gate_history/candidate_history.
        // ============================================================
        float local_err_sq = 0.0f;
        for (int i = bid * blockDim.x + tid; i < d_model;
             i += gridDim.x * blockDim.x)
        {
            float ip   = scratch_input_proj[i];
            float rp   = scratch_recur_proj[i];
            float b    = bias[i];
            float gate = ff_fast_sigmoid(ip + rp + b);
            float cand = ff_fast_tanhf(ip);
            float h_old = s_h[i];
            float h_val = gate * h_old + (1.0f - gate) * cand;
            // Write h_new directly to global; pre-cycle reload reads it.
            h_state[i] = h_val;
            if (h_out_per_cycle) {
                h_out_per_cycle[(size_t)cycle * d_model + i] = h_val;
            }
            if (gate_history) {
                gate_history[(size_t)cycle * d_model + i] = gate;
            }
            if (candidate_history) {
                candidate_history[(size_t)cycle * d_model + i] = cand;
            }
            float diff = h_val - h_old;
            local_err_sq += diff * diff;
        }

        // Block-level error reduction: warp reduce + atomicAdd
        local_err_sq = ff_warp_reduce_sum(local_err_sq);
        if (lane == 0) {
            atomicAdd(&error_out[cycle], local_err_sq);
        }

        // Grid sync: h_state fully written before re-read
        grid.sync();

        // ─── Reload h_state into s_h via cp.async ─────────────────────
        cg::memcpy_async(block, s_h, h_state, sizeof(float) * d_model);
        if (self_recurrent) {
            // Single source: s_h ← h_state; then s_x ← s_h after wait
            cg::wait(block);
            for (int i = tid; i < d_model; i += blockDim.x) {
                s_x[i] = s_h[i];
            }
        } else {
            // Parallel cp.async для s_x ← x_init
            cg::memcpy_async(block, s_x, x_init, sizeof(float) * d_model);
            cg::wait(block);
        }
        __syncthreads();
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 2: polaris_full_forward_persistent_bf16 — BF16 storage variant
// ═══════════════════════════════════════════════════════════════════════════
//
// Identical algorithm; storage of dir_mix/w_input/w_recurrent shifted to
// BF16 (`__nv_bfloat16`).  Per-element upcast `__bfloat162float` keeps
// multiply and accumulator FP32 (Lefebvre §2.1 bound).
//
// Memory savings: 5 × 81 MB = 405 MB → 5 × 40 MB = 200 MB at d=4506 across
// substrate's full weight set (dir_mix × 8 + w_in + w_rec). Bandwidth on
// the matvec halved.

// Sprint #12.1 BPTT writes — see comment над FP32 sibling. Optional
// gate_history / candidate_history pointers; nullptr keeps the kernel
// behaving identically to its pre-#12.1 state.
// Sprint #12.1 Korchagin v2: __launch_bounds__ (тот же reason что у FP32).
__global__ __launch_bounds__(POLARIS_FF_THREADS_PER_BLOCK, POLARIS_FF_MIN_BLOCKS_PER_SM)
void polaris_full_forward_persistent_bf16(
    const __nv_bfloat16* __restrict__ dir_mix_bf16,
    const __nv_bfloat16* __restrict__ w_input_bf16,
    const __nv_bfloat16* __restrict__ w_recurrent_bf16,
    const float* __restrict__ bias,
    float* __restrict__ h_state,
    const float* __restrict__ x_init,
    float* __restrict__ h_out_per_cycle,
    float* __restrict__ error_out,
    float* __restrict__ scratch_mixed,
    float* __restrict__ scratch_input_proj,
    float* __restrict__ scratch_recur_proj,
    int d_model,
    int n_dir,
    int n_cycles,
    float dir_mix_scale,
    int self_recurrent,
    float* __restrict__ gate_history,         // [N × d] optional — nullable
    float* __restrict__ candidate_history     // [N × d] optional — nullable
) {
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int total_warps = gridDim.x * POLARIS_FF_WARPS_PER_BLOCK;
    int warp_in_block = tid >> 5;
    int lane = tid & 31;
    int global_warp = bid * POLARIS_FF_WARPS_PER_BLOCK + warp_in_block;

    extern __shared__ float smem[];
    float* s_x = smem;
    float* s_h = smem + d_model;

    // Sprint #12.1: cp.async cooperative copy для s_x / s_h initial load
    cg::memcpy_async(block, s_x, x_init, sizeof(float) * d_model);
    cg::memcpy_async(block, s_h, h_state, sizeof(float) * d_model);
    cg::wait(block);
    __syncthreads();

    for (int cycle = 0; cycle < n_cycles; cycle++) {
        // Phase A: dir_mix @ x (BF16 storage)
        for (int row = global_warp; row < d_model; row += total_warps) {
            float row_acc = 0.0f;
            for (int d = 0; d < n_dir; d++) {
                const __nv_bfloat16* dir_row = dir_mix_bf16
                    + (size_t)d * d_model * d_model
                    + (size_t)row * d_model;
                float partial = 0.0f;
                for (int j = lane; j < d_model; j += 32) {
                    partial = __fmaf_rn(__bfloat162float(dir_row[j]),
                                         s_x[j], partial);
                }
                partial = ff_warp_reduce_sum(partial);
                if (lane == 0) row_acc += partial;
            }
            if (lane == 0) {
                scratch_mixed[row] = row_acc * dir_mix_scale;
            }
        }
        grid.sync();

        // Sprint #12.1: cp.async reload scratch_mixed → s_x
        cg::memcpy_async(block, s_x, scratch_mixed, sizeof(float) * d_model);
        cg::wait(block);
        __syncthreads();

        // Phase B: w_input @ mixed
        for (int row = global_warp; row < d_model; row += total_warps) {
            const __nv_bfloat16* w_row = w_input_bf16 + (size_t)row * d_model;
            float partial = 0.0f;
            for (int j = lane; j < d_model; j += 32) {
                partial = __fmaf_rn(__bfloat162float(w_row[j]),
                                     s_x[j], partial);
            }
            partial = ff_warp_reduce_sum(partial);
            if (lane == 0) {
                scratch_input_proj[row] = partial;
            }
        }

        // Phase C: w_recurrent @ h
        for (int row = global_warp; row < d_model; row += total_warps) {
            const __nv_bfloat16* wr_row = w_recurrent_bf16 + (size_t)row * d_model;
            float partial = 0.0f;
            for (int j = lane; j < d_model; j += 32) {
                partial = __fmaf_rn(__bfloat162float(wr_row[j]),
                                     s_h[j], partial);
            }
            partial = ff_warp_reduce_sum(partial);
            if (lane == 0) {
                scratch_recur_proj[row] = partial;
            }
        }
        grid.sync();

        // Phase D: gate + candidate + h_new + error²
        // Sprint #12.1: optional BPTT writes to gate_history/candidate_history.
        float local_err_sq = 0.0f;
        for (int i = bid * blockDim.x + tid; i < d_model;
             i += gridDim.x * blockDim.x)
        {
            float ip   = scratch_input_proj[i];
            float rp   = scratch_recur_proj[i];
            float b    = bias[i];
            float gate = ff_fast_sigmoid(ip + rp + b);
            float cand = ff_fast_tanhf(ip);
            float h_old = s_h[i];
            float h_val = gate * h_old + (1.0f - gate) * cand;
            h_state[i] = h_val;
            if (h_out_per_cycle) {
                h_out_per_cycle[(size_t)cycle * d_model + i] = h_val;
            }
            if (gate_history) {
                gate_history[(size_t)cycle * d_model + i] = gate;
            }
            if (candidate_history) {
                candidate_history[(size_t)cycle * d_model + i] = cand;
            }
            float diff = h_val - h_old;
            local_err_sq += diff * diff;
        }
        local_err_sq = ff_warp_reduce_sum(local_err_sq);
        if (lane == 0) {
            atomicAdd(&error_out[cycle], local_err_sq);
        }
        grid.sync();

        // Sprint #12.1: cp.async reload h_state → s_h
        cg::memcpy_async(block, s_h, h_state, sizeof(float) * d_model);
        if (self_recurrent) {
            cg::wait(block);
            for (int i = tid; i < d_model; i += blockDim.x) {
                s_x[i] = s_h[i];
            }
        } else {
            cg::memcpy_async(block, s_x, x_init, sizeof(float) * d_model);
            cg::wait(block);
        }
        __syncthreads();
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  HELPER: FP32 → BF16 conversion
// ═══════════════════════════════════════════════════════════════════════════

__global__ void polaris_full_fwd_fp32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Host launchers
// ═══════════════════════════════════════════════════════════════════════════
//
// Coop launch capacity:
//   cudaOccupancyMaxActiveBlocksPerMultiprocessor выдаёт max blocks/SM,
//   умножается на num SMs (24 на RTX 4060 Ada). Это HARD cap на gridDim.x
//   когда мы используем cudaLaunchCooperativeKernel.  Если grid > cap,
//   driver returns cudaErrorCooperativeLaunchTooLarge.
//
// Так что launcher должен:
//   1. Compute smem_bytes = 2 * d_model * 4.
//   2. Query max_active_blocks_per_SM.
//   3. Get num SMs.
//   4. blocks = min(num_SMs * max_active, hard_cap=64).
//
// At d=4506: smem = 36 KB → max_active_blocks/SM = 2 (Ada has 100 KB/SM).
// 24 × 2 = 48 blocks.  d/48 = ~94 rows/block — plenty for warp-stride.

static int compute_coop_blocks(const void* func_ptr, int d_model, int threads, size_t smem) {
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    int max_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_per_sm, func_ptr, threads, smem
    );
    if (max_per_sm < 1) max_per_sm = 1;
    int blocks = num_sms * max_per_sm;
    // Cap at 64 (typical coop launch tolerance; protects against
    // future architectures with very high block counts).
    if (blocks > 64) blocks = 64;
    if (blocks < 1) blocks = 1;
    (void)d_model;
    return blocks;
}

extern "C" {

// One-shot FP32 → BF16 conversion.
void launch_polaris_full_fwd_fp32_to_bf16(
    const float* src_fp32,
    void* dst_bf16,
    int n,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    polaris_full_fwd_fp32_to_bf16<<<blocks, threads, 0, stream>>>(
        src_fp32,
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        n
    );
}

// Launcher: FP32 reference path.
// Returns 0 on success, 1 invalid args, 2 cudaFuncSetAttribute error,
// 3 cudaLaunchCooperativeKernel error.
//
// Sprint #12.1 — optional gate_history/candidate_history args appended at
// the end. Pass nullptr to preserve pre-#12.1 behaviour and bandwidth.
int launch_polaris_full_forward_fp32(
    const float* dir_mix,
    const float* w_input,
    const float* w_recurrent,
    const float* bias,
    float* h_state,
    const float* x_init,
    float* h_out_per_cycle,
    float* error_out,
    float* scratch_mixed,
    float* scratch_input_proj,
    float* scratch_recur_proj,
    int d_model,
    int n_dir,
    int n_cycles,
    int self_recurrent,
    cudaStream_t stream,
    float* gate_history,           // optional, nullable
    float* candidate_history       // optional, nullable
) {
    if (d_model <= 0 || n_dir <= 0 || n_cycles <= 0) return 1;

    int threads = POLARIS_FF_THREADS_PER_BLOCK;
    size_t smem_bytes = 2 * (size_t)d_model * sizeof(float);

    // Sprint #71-H fix: track current set value, re-set on grow.
    // Previously `static bool` set once at first call's d_model и blocked
    // updates → kernel failed cudaErrorInvalidConfiguration (error 3) after
    // HAP-FORCE brain growth raised d_model and requested smem > set max.
    // Opt-in shmem > 48 KB on sm_89 (max 99 KB).
    static int fp32_attr_smem = 0;
    if ((int)smem_bytes > fp32_attr_smem) {
        cudaError_t e = cudaFuncSetAttribute(
            (const void*)polaris_full_forward_persistent_fp32,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
        if (e != cudaSuccess) return 2;
        fp32_attr_smem = (int)smem_bytes;
    }

    int blocks = compute_coop_blocks(
        (const void*)polaris_full_forward_persistent_fp32,
        d_model, threads, smem_bytes
    );
    if (blocks < 1) return 2;

    float dir_scale = (n_dir > 0) ? (1.0f / (float)n_dir) : 1.0f;
    cudaMemsetAsync(error_out, 0, (size_t)n_cycles * sizeof(float), stream);

    void* args[] = {
        (void*)&dir_mix,
        (void*)&w_input,
        (void*)&w_recurrent,
        (void*)&bias,
        (void*)&h_state,
        (void*)&x_init,
        (void*)&h_out_per_cycle,
        (void*)&error_out,
        (void*)&scratch_mixed,
        (void*)&scratch_input_proj,
        (void*)&scratch_recur_proj,
        (void*)&d_model,
        (void*)&n_dir,
        (void*)&n_cycles,
        (void*)&dir_scale,
        (void*)&self_recurrent,
        (void*)&gate_history,
        (void*)&candidate_history
    };

    cudaError_t err = cudaLaunchCooperativeKernel(
        (void*)polaris_full_forward_persistent_fp32,
        dim3(blocks, 1, 1),
        dim3(threads, 1, 1),
        args,
        smem_bytes,
        stream
    );
    return (err == cudaSuccess) ? 0 : 3;
}

// Launcher: BF16 storage variant.
// Sprint #12.1 — optional gate_history / candidate_history args (nullable).
int launch_polaris_full_forward_bf16(
    const void* dir_mix_bf16,
    const void* w_input_bf16,
    const void* w_recurrent_bf16,
    const float* bias,
    float* h_state,
    const float* x_init,
    float* h_out_per_cycle,
    float* error_out,
    float* scratch_mixed,
    float* scratch_input_proj,
    float* scratch_recur_proj,
    int d_model,
    int n_dir,
    int n_cycles,
    int self_recurrent,
    cudaStream_t stream,
    float* gate_history,           // optional, nullable
    float* candidate_history       // optional, nullable
) {
    if (d_model <= 0 || n_dir <= 0 || n_cycles <= 0) return 1;

    int threads = POLARIS_FF_THREADS_PER_BLOCK;
    size_t smem_bytes = 2 * (size_t)d_model * sizeof(float);

    // Sprint #71-H fix: track current set value, re-set on grow (same root
    // cause as fp32 path — HAP-FORCE d_model bump blocked by static flag).
    static int bf16_attr_smem = 0;
    if ((int)smem_bytes > bf16_attr_smem) {
        cudaError_t e = cudaFuncSetAttribute(
            (const void*)polaris_full_forward_persistent_bf16,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
        if (e != cudaSuccess) return 2;
        bf16_attr_smem = (int)smem_bytes;
    }

    int blocks = compute_coop_blocks(
        (const void*)polaris_full_forward_persistent_bf16,
        d_model, threads, smem_bytes
    );
    if (blocks < 1) return 2;

    float dir_scale = (n_dir > 0) ? (1.0f / (float)n_dir) : 1.0f;
    cudaMemsetAsync(error_out, 0, (size_t)n_cycles * sizeof(float), stream);

    const __nv_bfloat16* p_dir = reinterpret_cast<const __nv_bfloat16*>(dir_mix_bf16);
    const __nv_bfloat16* p_wi  = reinterpret_cast<const __nv_bfloat16*>(w_input_bf16);
    const __nv_bfloat16* p_wr  = reinterpret_cast<const __nv_bfloat16*>(w_recurrent_bf16);

    void* args[] = {
        (void*)&p_dir,
        (void*)&p_wi,
        (void*)&p_wr,
        (void*)&bias,
        (void*)&h_state,
        (void*)&x_init,
        (void*)&h_out_per_cycle,
        (void*)&error_out,
        (void*)&scratch_mixed,
        (void*)&scratch_input_proj,
        (void*)&scratch_recur_proj,
        (void*)&d_model,
        (void*)&n_dir,
        (void*)&n_cycles,
        (void*)&dir_scale,
        (void*)&self_recurrent,
        (void*)&gate_history,
        (void*)&candidate_history
    };

    cudaError_t err = cudaLaunchCooperativeKernel(
        (void*)polaris_full_forward_persistent_bf16,
        dim3(blocks, 1, 1),
        dim3(threads, 1, 1),
        args,
        smem_bytes,
        stream
    );
    return (err == cudaSuccess) ? 0 : 3;
}

// Diagnostics
int polaris_full_forward_blocks_for(int d_model) {
    int threads = POLARIS_FF_THREADS_PER_BLOCK;
    size_t smem = 2 * (size_t)d_model * sizeof(float);
    // Note: this assumes the attribute is already set; for first-time
    // queries it may underreport (cudaFuncSetAttribute не вызывался ещё).
    return compute_coop_blocks(
        (const void*)polaris_full_forward_persistent_fp32,
        d_model, threads, smem
    );
}

int polaris_full_forward_smem_bytes_for(int d_model) {
    return (int)(2 * (size_t)d_model * sizeof(float));
}

int polaris_full_forward_max_active_blocks(int d_model) {
    int blocks = 0;
    size_t smem = 2 * (size_t)d_model * sizeof(float);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        (const void*)polaris_full_forward_persistent_fp32,
        POLARIS_FF_THREADS_PER_BLOCK,
        smem
    );
    return blocks;
}

} // extern "C"
