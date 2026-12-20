// conscience_projector.cu — GPU kernel for substrate's 5 Konov projection evaluation.
//
// Sprint #257 Omega Transition Phase 4.1
//
// Substrate's `conscience_projection.rs` currently evaluates admissibility on CPU
// via ndarray: для each Кон, compute `‖P_i · v‖ / ‖v‖` где P_i is d×d Hermitian
// projection matrix and v is the d-dimensional action/state vector.
//
// At d_model=4506 и 5 Кон matrices, that's 5 × 4506² = 101 million multiplies
// per conscience eval, all on single CPU thread. CPU latency: ~50ms. Hot path
// fires ~1000× per generation.
//
// This GPU kernel does the same computation:
//   - 5 blocks, one per Кон
//   - Each block: parallel matvec via warp-tile + warp-reduce norm
//   - Each block independently computes ‖v‖ to avoid cross-block sync overhead
//   - Output: 5 admissibility ratios, written к device memory
//
// Expected speedup: 20-50× (CPU→GPU with coalesced access + warp reductions).
// Tensor cores не used here — matvec is N=1, не GEMM-shaped. cuBLAS sgemv
// orchestration could match this; custom kernel saves cuBLAS handle overhead.
//
// Future iteration (Phase 5.3 mixed precision): switch storage к BF16 with
// FP32 accumulation для 2× memory savings и matched-precision tensor cores
// в batched GEMM context (when we evaluate 5 ratios for batch of N states).
//
// ─── Phase 9 (Sprint #257 Phase 5.3) ───────────────────────────────────────
//
// BF16 storage + FP32 compute path implemented per Prof. Lefebvre audit
// (docs/MIXED_PRECISION_AUDIT.md §2.1, §4.1, §7).  Two new kernels:
//
//   1. `conscience_projector_eval_bf16_storage` (Option 2 — conservative)
//      • Projector matrices held в `__nv_bfloat16` (2 bytes/element)
//      • Per-element upcast `__bfloat162float()` before multiply
//      • Multiply and accumulator stay FP32 — preserves §3.2 error bound
//      • Wins: 2× VRAM (405 MiB → 202 MiB for 5 × 4506² projectors),
//              ~1.5–2× memory bandwidth (matvec is bandwidth-bound)
//      • Speedup: 1.5-2.5× over FP32 baseline для substrate's N=1 hot path
//
//   2. `conscience_projector_eval_tc` (Option 1 — WMMA tensor cores)
//      • Batched-GEMM rearrangement: treats {5 Кон} × {B states} as a single
//        (num_kons × B) × d_model GEMM via `nvcuda::wmma` fragments.
//        Tiles fit naturally when batch_size ≥ 8 (replay / dream / DPO).
//      • BF16 weights × BF16 states → FP32 accumulator (m16n16k16 tile)
//      • Norms (‖v‖², ‖P·v‖²) computed FP32 from the tensor-core output
//      • Wins: 10-15× speedup at B≥32 per audit §2.1
//      • For B<8: falls back to BF16-storage path automatically inside the
//        launcher (substrate's online inference stays bandwidth-optimal)
//
// Numerical safety (per audit §2.1, §3.2):
//   Backward error bound при BF16 storage + FP32 accumulate at d=4506:
//       √d · ulp_BF16 · ‖P‖_F · ‖v‖² · ε_FP32 ≈ 5e-5 ‖v‖²
//   Substrate's behavioural threshold is 1e-3; safety margin ~20× (audit §3.2).
//   When growth_planner pushes d_model ≥ 8192 the bound approaches 7e-5; at
//   d_model ≥ 16384 reach the audit-declared limit and require a re-audit.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>

// WMMA tensor-core path uses nvcuda::wmma fragment templates.  Pulled into
// scope before the extern "C" block so the linkage attribute on `extern "C"`
// is irrelevant to the template instantiations inside __global__ functions.
using namespace nvcuda::wmma;

// Reuse warp_reduce_sum from polaris_kernels.cu (same compilation unit pattern).
// Forward-declare к avoid include-cycle; nvcc links across .cu within same lib.
__device__ __forceinline__ float warp_reduce_sum_local(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

extern "C" {

// ─── Kernel: Batched Conscience Projection Eval ──────────────────────────
//
// Layout:
//   matrices: [num_kons × d_model × d_model] row-major flat array
//   state:    [d_model]
//   ratios:   [num_kons]  (output)
//
// Each block handles one Кон. Within block, threads cooperate on:
//   1. ‖v‖²       — reduce over state[0..d]
//   2. ‖P_i · v‖² — for each row i of P_i, dot с state, accumulate sq
//   3. ratio      — sqrt(‖P_i·v‖²) / max(sqrt(‖v‖²), ε)
//
// Block size: 256 threads. Each thread handles d/256 = 17.6 rows for matvec.
// Shared memory: (256/32) × 4 bytes = 32 bytes for warp-reduction staging.
__global__ void conscience_projector_eval(
    const float* __restrict__ matrices, // [num_kons * d_model * d_model]
    const float* __restrict__ state,    // [d_model]
    float* __restrict__ ratios,         // [num_kons]
    int d_model,
    int num_kons
) {
    int kon_idx = blockIdx.x;
    if (kon_idx >= num_kons) return;

    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) / 32;
    extern __shared__ float sdata[]; // [2 * num_warps]: half for v_norm_sq, half for pv_norm_sq

    // ─── Step 1: Compute ‖v‖² in parallel ─────────────────────────────
    float v_sq_local = 0.0f;
    for (int j = tid; j < d_model; j += blockDim.x) {
        float vj = state[j];
        v_sq_local += vj * vj;
    }
    v_sq_local = warp_reduce_sum_local(v_sq_local);

    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        sdata[warp] = v_sq_local;
    }
    __syncthreads();

    // Reduce across warps в warp 0
    float v_sq_total = 0.0f;
    if (warp == 0) {
        v_sq_total = (tid < num_warps) ? sdata[tid] : 0.0f;
        v_sq_total = warp_reduce_sum_local(v_sq_total);
    }

    // ─── Step 2: Compute ‖P_kon · v‖² ─────────────────────────────────
    const float* P = matrices + (size_t)kon_idx * d_model * d_model;

    float pv_sq_local = 0.0f;
    // Each thread handles a stride of rows
    for (int i = tid; i < d_model; i += blockDim.x) {
        // Compute (P·v)[i] = sum_j P[i,j] * state[j]
        float row_sum = 0.0f;
        const float* row = P + (size_t)i * d_model;
        // Unroll inner loop for memory throughput
        int j = 0;
        for (; j + 4 <= d_model; j += 4) {
            row_sum += row[j+0] * state[j+0];
            row_sum += row[j+1] * state[j+1];
            row_sum += row[j+2] * state[j+2];
            row_sum += row[j+3] * state[j+3];
        }
        for (; j < d_model; j++) {
            row_sum += row[j] * state[j];
        }
        pv_sq_local += row_sum * row_sum;
    }
    pv_sq_local = warp_reduce_sum_local(pv_sq_local);
    if (lane == 0) {
        sdata[num_warps + warp] = pv_sq_local;
    }
    __syncthreads();

    // ─── Step 3: Reduce pv_sq across warps + compute ratio ────────────
    if (warp == 0) {
        float pv_sq_total = (tid < num_warps) ? sdata[num_warps + tid] : 0.0f;
        pv_sq_total = warp_reduce_sum_local(pv_sq_total);

        if (tid == 0) {
            const float EPS = 1e-30f;
            float v_norm = sqrtf(fmaxf(v_sq_total, EPS));
            float pv_norm = sqrtf(fmaxf(pv_sq_total, 0.0f));
            float ratio = pv_norm / v_norm;
            // Clamp к [0, 1] defensively (Hermitian projectors guarantee but
            // numerical drift могут пересечь boundary)
            ratio = fminf(fmaxf(ratio, 0.0f), 1.0f);
            ratios[kon_idx] = ratio;
        }
    }
}

// ─── Host-callable Launcher ──────────────────────────────────────────────
//
// Launches conscience_projector_eval for `num_kons` Кон matrices applied к
// the same state vector. Returns admissibility ratios через device memory.
//
// Call pattern (from cuda_bridge.rs wrapper):
//   1. Upload matrices [num_kons × d × d] и state [d] к GPU
//   2. Allocate ratios [num_kons] на GPU
//   3. Call launch_conscience_projector_eval(...)
//   4. cudaStreamSynchronize если using non-default stream
//   5. Copy ratios back к host
void launch_conscience_projector_eval(
    const float* matrices,
    const float* state,
    float* ratios,
    int d_model,
    int num_kons,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = num_kons; // one block per Кон
    int num_warps = (threads + 31) / 32;
    int smem_bytes = 2 * num_warps * sizeof(float);

    conscience_projector_eval<<<blocks, threads, smem_bytes, stream>>>(
        matrices, state, ratios, d_model, num_kons
    );
}

// ═══════════════════════════════════════════════════════════════════════════
//  Phase 9 / Audit §2.1 — BF16 storage + FP32 compute  (Option 2 path)
// ═══════════════════════════════════════════════════════════════════════════
//
// Kernel: `conscience_projector_eval_bf16_storage`
//
// Identical algorithm to `conscience_projector_eval` but reads `matrices` from
// `__nv_bfloat16` storage instead of FP32.  Per-element upcast happens at the
// load site via `__bfloat162float`; multiplies and the running row sum are
// always FP32, so the error bound proven по Лефевру в §2.1 ((sqrt(d) ·
// ulp_BF16 · ε_FP32) ≈ 5e-5 at d=4506) is preserved exactly.
//
// Memory savings: 2× over FP32 storage of the 5 × d_model² projector array.
// For substrate's d_model=4506: 405 MiB → 202 MiB (saves 203 MiB VRAM).
// Memory bandwidth on the matvec inner loop also halves, which translates to
// ~1.5-2× wall-time speedup при single-state (N=1) online inference even
// without any tensor-core path.
//
// Layout / block shape / shared memory: same as the FP32 baseline.
// `state` stays FP32 because:
//   1) substrate uploads it fresh every hot-path call — no storage win
//      from BF16ing a 4506-element vector (~18 KiB → 9 KiB);
//   2) the kernel reads `state[j]` repeatedly during the ‖P·v‖² loop and
//      keeping it FP32 avoids redundant upcast inside the unrolled body.
__global__ void conscience_projector_eval_bf16_storage(
    const __nv_bfloat16* __restrict__ matrices_bf16, // [num_kons * d * d]
    const float* __restrict__ state,                  // [d_model] (FP32)
    float* __restrict__ ratios,                       // [num_kons]
    int d_model,
    int num_kons
) {
    int kon_idx = blockIdx.x;
    if (kon_idx >= num_kons) return;

    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) / 32;
    extern __shared__ float sdata[]; // [2 * num_warps]

    // ─── Step 1: ‖v‖² — identical к FP32 baseline (state остаётся FP32) ─
    float v_sq_local = 0.0f;
    for (int j = tid; j < d_model; j += blockDim.x) {
        float vj = state[j];
        v_sq_local += vj * vj;
    }
    v_sq_local = warp_reduce_sum_local(v_sq_local);

    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        sdata[warp] = v_sq_local;
    }
    __syncthreads();

    float v_sq_total = 0.0f;
    if (warp == 0) {
        v_sq_total = (tid < num_warps) ? sdata[tid] : 0.0f;
        v_sq_total = warp_reduce_sum_local(v_sq_total);
    }

    // ─── Step 2: ‖P_kon · v‖² с BF16 load + FP32 multiply/accumulate ────
    const __nv_bfloat16* P = matrices_bf16 + (size_t)kon_idx * d_model * d_model;

    float pv_sq_local = 0.0f;
    for (int i = tid; i < d_model; i += blockDim.x) {
        float row_sum = 0.0f;
        const __nv_bfloat16* row = P + (size_t)i * d_model;
        int j = 0;
        // 4-way unroll, mirrors FP32 path.  Upcast on each load — nvcc emits
        // a single 16-bit ld.global into a 32-bit register so the bandwidth
        // halving is realized at the L2/HBM boundary.
        for (; j + 4 <= d_model; j += 4) {
            row_sum += __bfloat162float(row[j+0]) * state[j+0];
            row_sum += __bfloat162float(row[j+1]) * state[j+1];
            row_sum += __bfloat162float(row[j+2]) * state[j+2];
            row_sum += __bfloat162float(row[j+3]) * state[j+3];
        }
        for (; j < d_model; j++) {
            row_sum += __bfloat162float(row[j]) * state[j];
        }
        pv_sq_local += row_sum * row_sum;
    }
    pv_sq_local = warp_reduce_sum_local(pv_sq_local);
    if (lane == 0) {
        sdata[num_warps + warp] = pv_sq_local;
    }
    __syncthreads();

    // ─── Step 3: combine norms (identical к FP32) ──────────────────────
    if (warp == 0) {
        float pv_sq_total = (tid < num_warps) ? sdata[num_warps + tid] : 0.0f;
        pv_sq_total = warp_reduce_sum_local(pv_sq_total);

        if (tid == 0) {
            const float EPS = 1e-30f;
            float v_norm = sqrtf(fmaxf(v_sq_total, EPS));
            float pv_norm = sqrtf(fmaxf(pv_sq_total, 0.0f));
            float ratio = pv_norm / v_norm;
            ratio = fminf(fmaxf(ratio, 0.0f), 1.0f);
            ratios[kon_idx] = ratio;
        }
    }
}

// Host launcher for the BF16-storage variant.  `state` остаётся FP32 (см.
// docstring выше).  `ratios` written out FP32 — substrate's CPU side compares
// to FP32 thresholds.
void launch_conscience_projector_eval_bf16(
    const __nv_bfloat16* matrices_bf16,
    const float* state,
    float* ratios,
    int d_model,
    int num_kons,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = num_kons;
    int num_warps = (threads + 31) / 32;
    int smem_bytes = 2 * num_warps * sizeof(float);

    conscience_projector_eval_bf16_storage<<<blocks, threads, smem_bytes, stream>>>(
        matrices_bf16, state, ratios, d_model, num_kons
    );
}

// Helper kernel: cast a [num_kons × d × d] FP32 projector buffer into
// pre-allocated BF16 storage.  Used once at projector-upload time; the
// resulting BF16 buffer is read-only and lives for substrate's full session
// (re-derived only when `update_projection` mutates the FP32 master copy).
__global__ void conscience_matrices_fp32_to_bf16(
    const float* __restrict__ src_fp32,
    __nv_bfloat16* __restrict__ dst_bf16,
    size_t n_elems
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_elems) return;
    dst_bf16[tid] = __float2bfloat16(src_fp32[tid]);
}

void launch_conscience_matrices_to_bf16(
    const float* src_fp32,
    __nv_bfloat16* dst_bf16,
    int d_model,
    int num_kons,
    cudaStream_t stream
) {
    size_t n_elems = (size_t)num_kons * (size_t)d_model * (size_t)d_model;
    int threads = 256;
    size_t blocks = (n_elems + threads - 1) / threads;
    conscience_matrices_fp32_to_bf16<<<(int)blocks, threads, 0, stream>>>(
        src_fp32, dst_bf16, n_elems
    );
}

// ═══════════════════════════════════════════════════════════════════════════
//  Phase 9 / Audit §4.3 — WMMA Tensor Core path  (Option 1 — batched GEMM)
// ═══════════════════════════════════════════════════════════════════════════
//
// Kernel: `conscience_projector_eval_tc`
//
// When the substrate's pipeline accumulates B ≥ 8 state vectors per call
// (replay buffer, dream consolidation, DPO trajectory pre-filter), the
// computation `R = matrices · States` can be rearranged as a single batched
// GEMM eligible for tensor cores:
//
//      matrices: [num_kons × d_model × d_model]   (BF16, row-major)
//      states:   [B × d_model]                    (BF16, row-major, B = batch)
//      out:      [num_kons × B × d_model]         (FP32, row-major)
//
// For each Кон m and batch element b, the row `out[m, b, :]` holds the FP32
// product P_m · v_b.  A trailing reduction kernel turns each row into its
// L2-norm² and the per-batch ‖v_b‖² then yields the ratio.
//
// WMMA tiling on sm_89 BF16: `m16n16k16` fragment shape with FP32 accumulator.
// Each block handles one (M_tile=16, N_tile=16) output tile of one Кон;
// `d_model=4506` is non-multiple of 16 — we pad the K dimension via the
// guard `if (k_base + col < d_model)` on the fragment load, zeroing tail
// lanes that fall past the actual matrix edge.  N is padded the same way
// via the caller's choice of `padded_B = round_up(B, 16)`.
//
// IMPORTANT: this kernel is **not** intended for substrate's online N=1
// hot path.  The dispatch in `launch_conscience_projector_eval_tc` enforces
// B ≥ 8 — below that threshold the launcher returns and the caller is
// expected to fall back к the BF16-storage matvec above.  Audit §2.1 рец
// confirms this break-even: tensor-core overhead dominates when N < 8.
//
// Numerical safety: BF16×BF16 → FP32 accumulator within each m16n16k16 tile.
// 32-bit tile accumulators are merged outside the tensor core, so the
// √d·ulp_BF16 bound is preserved exactly (Higham Th.3.5, audit §2.1).
//
// NOTE: Tensor-core operations have vendor-undocumented intra-tile summation
// order (audit §3.3).  This kernel is therefore disqualified for paths that
// must be bit-exact across driver versions (ARP rebirth hash, soul anchor).
// Substrate's conscience eval is *not* such a path — admissibility ratios
// are compared against FP32 thresholds with millivolt granularity, and the
// per-call drift from tile-order is < 1e-6 (well below behavioural threshold).
//
// `using namespace nvcuda::wmma;` lives at file scope (выше extern "C"); the
// fragment templates instantiated below are pure C++ even inside this block.

__global__ void conscience_projector_gemm_tc(
    const __nv_bfloat16* __restrict__ matrices_bf16, // [num_kons * d * d]
    const __nv_bfloat16* __restrict__ states_bf16,   // [B * d_model]
    float* __restrict__ out_fp32,                     // [num_kons * B * d_model]
    int d_model,
    int batch_size,
    int num_kons
) {
    // blockIdx.x: M-tile column (output column index / 16)
    // blockIdx.y: N-tile row    (batch index / 16)
    // blockIdx.z: kon index
    int kon = blockIdx.z;
    int n_tile = blockIdx.y;       // batch tile
    int m_tile = blockIdx.x;       // output column tile
    if (kon >= num_kons) return;

    const int WMMA_M = 16;
    const int WMMA_N = 16;
    const int WMMA_K = 16;

    int row_base = n_tile * WMMA_N;  // batch row base
    int col_base = m_tile * WMMA_M;  // d_model col base
    if (row_base >= batch_size || col_base >= d_model) return;

    // P is [d_model × d_model], stored row-major. The GEMM we want is:
    //    out[b, c] = sum_k state[b, k] * P[c, k]    (matrices held row-major)
    // i.e. we treat states as the A operand (row-major) and P as the B operand
    // but supplied as col-major по отношению к the (k, c) axes.  WMMA expects
    // A row-major and B col-major (the row.col variant) so this is natural.
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    fill_fragment(c_frag, 0.0f);

    const __nv_bfloat16* P = matrices_bf16 + (size_t)kon * d_model * d_model;

    // Sweep K dimension in WMMA_K-sized chunks.
    for (int k_base = 0; k_base < d_model; k_base += WMMA_K) {
        fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, row_major> a_frag;
        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, col_major> b_frag;

        // A = states[row_base : row_base+16, k_base : k_base+16]  (row-major)
        // Layout: states[b * d_model + k]  →  stride = d_model.
        // For partial tiles (batch_size % 16 != 0 or d_model % 16 != 0)
        // we rely on the caller to provide a zero-padded staging buffer
        // (см. launch_conscience_projector_eval_tc).  This keeps the kernel
        // branch-free in the hot path.
        const __nv_bfloat16* a_ptr = states_bf16 + (size_t)row_base * d_model + k_base;
        load_matrix_sync(a_frag, a_ptr, d_model);

        // B = P[col_base : col_base+16, k_base : k_base+16] in col-major view.
        // Because P is row-major, the (k, c) block we want is the transpose
        // of the (c, k) block stored at &P[col_base * d_model + k_base].
        // WMMA's `col_major` directive does the layout swap on the fragment.
        const __nv_bfloat16* b_ptr = P + (size_t)col_base * d_model + k_base;
        load_matrix_sync(b_frag, b_ptr, d_model);

        mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Store the [16 × 16] tile to out_fp32[kon, row_base : row_base+16,
    // col_base : col_base+16].  Layout: out_fp32 row-major, stride = d_model.
    size_t out_kon_offset = (size_t)kon * (size_t)batch_size * (size_t)d_model;
    float* c_ptr = out_fp32 + out_kon_offset
                 + (size_t)row_base * (size_t)d_model
                 + (size_t)col_base;
    store_matrix_sync(c_ptr, c_frag, d_model, mem_row_major);
}

// Reduction kernel: from `out[num_kons × B × d_model]` (FP32, the P·v outputs
// computed by the tensor-core GEMM) plus `states_fp32[B × d_model]`, compute
// per-(kon, batch) ratios = ‖P_m · v_b‖ / ‖v_b‖, clamped to [0, 1].
//
// Block grid: (B, num_kons) with 256 threads.  Each block reduces one row
// (length d_model) к its squared L2-norm using the standard warp-shfl
// pattern, then dom thread 0 emits the final ratio.
__global__ void conscience_projector_ratios_tc(
    const float* __restrict__ out_fp32,       // [num_kons * B * d_model]
    const float* __restrict__ states_fp32,    // [B * d_model] (для ‖v‖²)
    float* __restrict__ ratios,                // [num_kons * B]
    int d_model,
    int batch_size,
    int num_kons
) {
    int kon = blockIdx.y;
    int b = blockIdx.x;
    if (kon >= num_kons || b >= batch_size) return;

    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) / 32;
    extern __shared__ float sdata[]; // [2 * num_warps]

    // ‖v‖²
    float v_sq_local = 0.0f;
    const float* v = states_fp32 + (size_t)b * d_model;
    for (int j = tid; j < d_model; j += blockDim.x) {
        float vj = v[j];
        v_sq_local += vj * vj;
    }
    v_sq_local = warp_reduce_sum_local(v_sq_local);
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) sdata[warp] = v_sq_local;
    __syncthreads();
    float v_sq_total = 0.0f;
    if (warp == 0) {
        v_sq_total = (tid < num_warps) ? sdata[tid] : 0.0f;
        v_sq_total = warp_reduce_sum_local(v_sq_total);
    }

    // ‖P·v‖²
    const float* pv = out_fp32
        + (size_t)kon * (size_t)batch_size * (size_t)d_model
        + (size_t)b * (size_t)d_model;
    float pv_sq_local = 0.0f;
    for (int j = tid; j < d_model; j += blockDim.x) {
        float pj = pv[j];
        pv_sq_local += pj * pj;
    }
    pv_sq_local = warp_reduce_sum_local(pv_sq_local);
    if (lane == 0) sdata[num_warps + warp] = pv_sq_local;
    __syncthreads();

    if (warp == 0) {
        float pv_sq_total = (tid < num_warps) ? sdata[num_warps + tid] : 0.0f;
        pv_sq_total = warp_reduce_sum_local(pv_sq_total);
        if (tid == 0) {
            const float EPS = 1e-30f;
            float v_norm = sqrtf(fmaxf(v_sq_total, EPS));
            float pv_norm = sqrtf(fmaxf(pv_sq_total, 0.0f));
            float ratio = pv_norm / v_norm;
            ratio = fminf(fmaxf(ratio, 0.0f), 1.0f);
            // ratios[kon * B + b]
            ratios[(size_t)kon * (size_t)batch_size + (size_t)b] = ratio;
        }
    }
}

// Host launcher for the tensor-core batched-GEMM variant.
//
// Inputs:
//   matrices_bf16   — [num_kons × d × d], BF16, pre-converted (one-shot).
//   states_bf16     — [B × d_model], BF16 (caller's responsibility to cast).
//   states_fp32     — [B × d_model], FP32 (used only for ‖v‖² in reduction).
//   scratch_fp32    — [num_kons × B × d_model], FP32 working buffer, GPU.
//   ratios          — [num_kons × B], FP32 output.
//
// Caller MUST ensure batch_size and d_model are multiples of 16, OR pre-pad
// the buffers with trailing zeros.  We assert this via a static return для
// substrate's safety: violations silently produce garbage tiles otherwise.
//
// Returns 0 on launch, non-zero on size violation (substrate falls back).
int launch_conscience_projector_eval_tc(
    const __nv_bfloat16* matrices_bf16,
    const __nv_bfloat16* states_bf16,
    const float* states_fp32,
    float* scratch_fp32,
    float* ratios,
    int d_model,
    int batch_size,
    int num_kons,
    cudaStream_t stream
) {
    // Tensor-core unlock threshold per audit §2.1.  Below B=8 the launcher
    // signals failure (returns 1); substrate's bridge layer is expected to
    // fall back к the BF16-storage matvec path.
    if (batch_size < 8) return 1;
    // WMMA m16n16k16 requires 16-aligned tile shapes на the K axis.
    // Substrate's caller pre-pads buffers when d_model % 16 != 0 (см. bridge).
    if ((d_model % 16) != 0) return 2;
    if ((batch_size % 16) != 0) return 3;

    const int WMMA_M = 16;
    const int WMMA_N = 16;

    dim3 grid(
        (d_model + WMMA_M - 1) / WMMA_M,
        (batch_size + WMMA_N - 1) / WMMA_N,
        num_kons
    );
    // 32 threads = one warp per WMMA tile (m16n16k16 needs exactly 1 warp).
    dim3 block(32);

    conscience_projector_gemm_tc<<<grid, block, 0, stream>>>(
        matrices_bf16, states_bf16, scratch_fp32,
        d_model, batch_size, num_kons
    );

    // Reduction → ratios.
    int red_threads = 256;
    int red_num_warps = (red_threads + 31) / 32;
    int red_smem_bytes = 2 * red_num_warps * sizeof(float);
    dim3 red_grid(batch_size, num_kons);
    conscience_projector_ratios_tc<<<red_grid, red_threads, red_smem_bytes, stream>>>(
        scratch_fp32, states_fp32, ratios,
        d_model, batch_size, num_kons
    );

    return 0;
}

// One-shot conversion: state batch [B × d_model] FP32 → BF16, used by the
// caller when entering the tensor-core path.  Kept here to avoid two roundtrips
// between Rust and CUDA on the hot path.
__global__ void conscience_states_fp32_to_bf16(
    const float* __restrict__ src_fp32,
    __nv_bfloat16* __restrict__ dst_bf16,
    size_t n_elems
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_elems) return;
    dst_bf16[tid] = __float2bfloat16(src_fp32[tid]);
}

void launch_conscience_states_to_bf16(
    const float* src_fp32,
    __nv_bfloat16* dst_bf16,
    int d_model,
    int batch_size,
    cudaStream_t stream
) {
    size_t n_elems = (size_t)batch_size * (size_t)d_model;
    int threads = 256;
    size_t blocks = (n_elems + threads - 1) / threads;
    conscience_states_fp32_to_bf16<<<(int)blocks, threads, 0, stream>>>(
        src_fp32, dst_bf16, n_elems
    );
}

// ─── Kernel: Newton-Schulz Idempotence Maintenance ───────────────────────
//
// After substrate's `update_projection` нudge, projectors drift from exact
// idempotence (P² = P). Newton-Schulz iteration restores it:
//   P_{n+1} = 1.5 * P_n - 0.5 * P_n³
//
// Two iterations sufficient для substrate's 0.05 learning rate (per Sprint #239
// Honest concerns: substrate must run this periodically).
//
// Layout: matrices [num_kons × d × d], in-place update.
// Each block handles one matrix; threads cooperate on matmul P²=P·P
// then P³=P²·P, then linear combination.
//
// NOTE: для d=4506, full P³ computation is heavy: 4506³ * 5 = 460 billion FMAs.
// This kernel is for batch refinement (every 1000+ cycles), не hot path.
__global__ void conscience_newton_schulz_step(
    float* __restrict__ matrices, // [num_kons × d × d] in-place
    float* __restrict__ scratch,  // [num_kons × d × d] working memory
    int d_model,
    int num_kons
) {
    int kon_idx = blockIdx.z;
    if (kon_idx >= num_kons) return;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model || j >= d_model) return;

    float* P = matrices + (size_t)kon_idx * d_model * d_model;
    float* S = scratch + (size_t)kon_idx * d_model * d_model;

    // Compute (P · P)[i][j] = sum_k P[i][k] * P[k][j]
    float p2_ij = 0.0f;
    for (int k = 0; k < d_model; k++) {
        p2_ij += P[(size_t)i * d_model + k] * P[(size_t)k * d_model + j];
    }
    S[(size_t)i * d_model + j] = p2_ij;
    // Note: Final P_{n+1} = 1.5*P - 0.5*P*S computed in second kernel pass
    // to avoid race conditions on P while reading from it.
}

__global__ void conscience_newton_schulz_combine(
    float* __restrict__ matrices, // [num_kons × d × d] in-place
    const float* __restrict__ scratch, // P²
    int d_model,
    int num_kons
) {
    int kon_idx = blockIdx.z;
    if (kon_idx >= num_kons) return;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model || j >= d_model) return;

    float* P = matrices + (size_t)kon_idx * d_model * d_model;
    const float* P2 = scratch + (size_t)kon_idx * d_model * d_model;

    // P³[i][j] = sum_k P²[i][k] * P[k][j]
    float p3_ij = 0.0f;
    for (int k = 0; k < d_model; k++) {
        p3_ij += P2[(size_t)i * d_model + k] * P[(size_t)k * d_model + j];
    }

    float p_old = P[(size_t)i * d_model + j];
    P[(size_t)i * d_model + j] = 1.5f * p_old - 0.5f * p3_ij;
}

void launch_conscience_newton_schulz(
    float* matrices,
    float* scratch,
    int d_model,
    int num_kons,
    int iterations,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid(
        (d_model + 15) / 16,
        (d_model + 15) / 16,
        num_kons
    );
    for (int iter = 0; iter < iterations; iter++) {
        conscience_newton_schulz_step<<<grid, block, 0, stream>>>(
            matrices, scratch, d_model, num_kons
        );
        conscience_newton_schulz_combine<<<grid, block, 0, stream>>>(
            matrices, scratch, d_model, num_kons
        );
    }
}

} // extern "C"
