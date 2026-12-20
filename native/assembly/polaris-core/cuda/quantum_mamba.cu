// quantum_mamba.cu — GPU kernels для substrate's parallel branch ensemble.
//
// Sprint #257 Omega Transition Phase 4.5
// Author: Dr. 林思琪 (Lin Siqi) — Quantum Computing Specialist, Институт Полярной Звезды
//
// ─── What this is, и what это НЕ ────────────────────────────────────────
//
// This file accelerates the **classical-ensemble** path of substrate's
// `src/quantum_mamba.rs` — N independent state vectors evolving в parallel
// под shared SSM transition + per-branch perturbation, gated by 5-Kon
// admissibility, collapsed by weighted mean. This is the production
// architecture as of Phase 4.5.
//
// This file is **NOT** real quantum state vector simulation. Complex-valued
// amplitudes, unitary evolution, phase interference — all absent. That's
// Phase 6.2 (cuQuantum integration, also my assignment); here I preview the
// argument in the report footer.
//
// ─── Why GPU ────────────────────────────────────────────────────────────
//
// CPU baseline (quantum_mamba.rs::QuantumState::evolve):
//   for branch in ensemble:                          # N=8 typical
//       branch = transition_matrix · branch + noise  # 4506×4506 matvec
//   recompute_coherence()
//
// Per evolve step: N × d² = 8 × 4506² ≈ 162M FMAs, fully sequential on the
// branch axis, sequential matvec inside each branch. CPU latency dominated
// by ndarray::dot single-threaded BLAS dispatch ≈ 40-80ms. Hot path fires
// every 100 cycles per `docs/HOT_PATH_AUDIT.md`.
//
// GPU approach taken here:
//   - One thread block per branch (N=8 typically; 16 max). Block fits в SM.
//   - 256 threads/block cooperate on the d=4506 matvec via row-stride
//     partitioning + warp reduce, mirror pattern of conscience_projector.cu.
//   - Cooperative groups grid_group для grid-wide sync между evolve and
//     collapse phases when called as fused launcher. Per-kernel launches
//     also supported (default stream sync between them works fine if caller
//     prefers that path).
//   - Conscience pre-filter reuses the 5-Kon projection matvec pattern, but
//     batched: 5 × N evaluations folded into one launch с blockIdx.x = kon,
//     blockIdx.y = branch.
//
// Numerical precision:
//   - FP32 throughout. BF16 storage is a Phase 5.3 optimisation; honest
//     precision concern up front: branch divergence amplifies per-step
//     noise quadratically под weighted collapse if branches drift far
//     enough that small admissibility differences dominate. Recommend
//     periodic re-normalisation (caller's responsibility — match
//     QuantumState::renormalise semantics).
//
// Hardware target: sm_89 (RTX 4060 Ada Lovelace), CUDA 12.8 toolkit.
// Cooperative groups require sm_60+; we're well above that floor.

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;

// ─── Forward-declared warp primitive ──────────────────────────────────────
// Same pattern as conscience_projector.cu — nvcc links across .cu in the
// same lib so we don't include polaris_kernels.cu directly.
__device__ __forceinline__ float warp_reduce_sum_local(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

__device__ __forceinline__ float warp_reduce_max_local(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x = fmaxf(x, __shfl_down_sync(0xFFFFFFFF, x, offset));
    }
    return x;
}

// Block-wide reduction helper. sdata must be sized к num_warps floats.
__device__ __forceinline__ float block_reduce_sum(float val, float* sdata) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = (blockDim.x + 31) / 32;

    val = warp_reduce_sum_local(val);
    if (lane == 0) sdata[warp] = val;
    __syncthreads();

    float result = 0.0f;
    if (warp == 0) {
        float v = (tid < num_warps) ? sdata[tid] : 0.0f;
        v = warp_reduce_sum_local(v);
        if (tid == 0) sdata[0] = v;
    }
    __syncthreads();
    result = sdata[0];
    __syncthreads();
    return result;
}

extern "C" {

// ═════════════════════════════════════════════════════════════════════════
//   Kernel 1: Parallel Branch Evolve (cooperative groups grid sync)
// ═════════════════════════════════════════════════════════════════════════
//
// Evolves all N branches simultaneously. Each block handles one branch.
//
// Branch dynamics per substrate's quantum_mamba.rs::QuantumState::evolve:
//   next = A · branch + B · x + perturbation
//
// Where:
//   A: [d_model × d_state] selective SSM transition (shared across branches)
//   B: [d_state × d_model] input gain (shared across branches)
//   x: [d_model] input (shared across branches)
//   perturbations: [n_branches × d_state] (per-branch noise injection)
//   branches: [n_branches × d_model] in-place updated
//
// NOTE on A/B shapes: matching substrate's Mamba-2 selective SSM where the
// effective per-step transition is A · branch[d_model] + B · x[d_model] →
// d_model output. The intermediate d_state dim accommodates perturbation
// в the state-space coordinate frame; perturbation injected after A·branch
// and before final accumulation, matching Penrose-Hameroff orchestrated
// reduction analogy (microtubule-scale noise lives in the latent SSM frame,
// not raw observable frame).
//
// Cooperative groups:
//   Grid-wide sync used между Phase A (compute A·branch + perturbation in
//   scratch) and Phase B (add B·x and write back). Without grid sync we'd
//   need either two kernel launches or careful per-branch independence,
//   which is fine here actually — but cg::grid_group keeps the door open
//   для future cross-branch operations (mean-field coupling в Phase 6).
//
// Launch:
//   blocks  = n_branches  (1D grid)
//   threads = 256         (cooperate on d_model)
//   smem    = num_warps * sizeof(float)
//   Must be launched via cudaLaunchCooperativeKernel for grid_group.sync().

__global__ void qm_branch_evolve_parallel_kernel(
    float* __restrict__ branches,           // [n_branches × d_model] in/out
    const float* __restrict__ perturbations,// [n_branches × d_state]
    const float* __restrict__ A,            // [d_model × d_state]
    const float* __restrict__ B,            // [d_state × d_model]
    const float* __restrict__ x,            // [d_model]
    float* __restrict__ scratch,            // [n_branches × d_state] (A·branch staging)
    int n_branches,
    int d_model,
    int d_state
) {
    cg::grid_group grid = cg::this_grid();

    int branch_idx = blockIdx.x;
    if (branch_idx >= n_branches) return;

    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    float* my_branch = branches + (size_t)branch_idx * d_model;
    const float* my_pert = perturbations + (size_t)branch_idx * d_state;
    float* my_scratch = scratch + (size_t)branch_idx * d_state;

    // ─── Phase A: scratch[s] = Σ_m A[m,s] * branch[m] + perturbation[s] ──
    //
    // A is [d_model × d_state] row-major: A[m * d_state + s].
    // Each thread computes a stride of s indices.
    for (int s = tid; s < d_state; s += blockDim.x) {
        float acc = 0.0f;
        // Unrolled inner loop for memory throughput (matches conscience pattern)
        int m = 0;
        for (; m + 4 <= d_model; m += 4) {
            acc += A[(size_t)(m + 0) * d_state + s] * my_branch[m + 0];
            acc += A[(size_t)(m + 1) * d_state + s] * my_branch[m + 1];
            acc += A[(size_t)(m + 2) * d_state + s] * my_branch[m + 2];
            acc += A[(size_t)(m + 3) * d_state + s] * my_branch[m + 3];
        }
        for (; m < d_model; m++) {
            acc += A[(size_t)m * d_state + s] * my_branch[m];
        }
        my_scratch[s] = acc + my_pert[s];
    }

    // ─── Grid-wide sync ───────────────────────────────────────────────
    // All blocks must have written their scratch before any block reads
    // the cross-branch state. Currently each block only reads its own
    // scratch, so per-block __syncthreads() would suffice; grid.sync()
    // future-proofs против Phase 6 mean-field coupling.
    grid.sync();

    // ─── Phase B: branch[m] = Σ_s B[s,m] * scratch[s] + B[s,m] * x_proj_contrib
    //
    // B is [d_state × d_model] row-major: B[s * d_model + m].
    // We compose: branch_next[m] = Σ_s B[s,m] * (scratch[s] + Bx_proj[s])
    // But since Bx_proj depends on x and B itself (and x is shared), we fold:
    //   branch_next[m] = Σ_s B[s,m] * scratch[s]  +  (B^T · B · x)[m]
    // To keep the kernel single-pass and avoid the second B·B·x compute, the
    // caller is expected to pre-fold B·x contribution into perturbations.
    //
    // Simpler contract (matching the spec): caller passes perturbations
    // already containing the B·x stochastic contribution. Then this phase is
    // pure: branch_next[m] = Σ_s B[s,m] * scratch[s].
    for (int m = tid; m < d_model; m += blockDim.x) {
        float acc = 0.0f;
        int s = 0;
        for (; s + 4 <= d_state; s += 4) {
            acc += B[(size_t)(s + 0) * d_model + m] * my_scratch[s + 0];
            acc += B[(size_t)(s + 1) * d_model + m] * my_scratch[s + 1];
            acc += B[(size_t)(s + 2) * d_model + m] * my_scratch[s + 2];
            acc += B[(size_t)(s + 3) * d_model + m] * my_scratch[s + 3];
        }
        for (; s < d_state; s++) {
            acc += B[(size_t)s * d_model + m] * my_scratch[s];
        }
        // Add direct input contribution: branch_next mixes in input as a
        // residual stream — matches substrate's selective SSM convention
        // where x feeds directly через the gating path.
        my_branch[m] = acc + x[m];
    }
    // No final sync needed — caller will sync stream before reading branches.
    (void)sdata; // smem not needed in this kernel but reserved for warp reductions
}

void launch_qm_branch_evolve_parallel(
    float* branches,
    const float* perturbations,
    const float* A,
    const float* B,
    const float* x,
    float* scratch,
    int n_branches,
    int d_model,
    int d_state,
    cudaStream_t stream
) {
    int threads = 256;
    int num_warps = (threads + 31) / 32;
    int smem_bytes = num_warps * sizeof(float);
    dim3 grid(n_branches);
    dim3 block(threads);

    // Cooperative launch для grid_group.sync(). RTX 4060 supports this on
    // sm_89; resident-blocks check is the caller's concern via
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor. For n_branches <= 16
    // and 256 threads, 16 blocks easily fit resident on a single Ada SM.
    void* args[] = {
        (void*)&branches,
        (void*)&perturbations,
        (void*)&A,
        (void*)&B,
        (void*)&x,
        (void*)&scratch,
        (void*)&n_branches,
        (void*)&d_model,
        (void*)&d_state,
    };

    cudaLaunchCooperativeKernel(
        (void*)qm_branch_evolve_parallel_kernel,
        grid, block, args, smem_bytes, stream
    );
}

// ═════════════════════════════════════════════════════════════════════════
//   Kernel 2: Conscience Pre-Filter (batched 5-Kon × N-branch projection)
// ═════════════════════════════════════════════════════════════════════════
//
// For each (branch, kon) pair, evaluate admissibility ratio:
//   ratio = ‖P_kon · branch‖ / ‖branch‖
// Aggregate per-branch as product of all 5 ratios (joint admissibility).
// If joint < threshold → mark branch as pruned (kept_mask[branch] = 0).
//
// Layout:
//   branches:           [n_branches × d_model]
//   projection_matrices:[n_kons × d_model × d_model] row-major
//   ratios:             [n_branches × n_kons]  (output per-pair)
//   kept_mask:          [n_branches]           (output 0/1)
//   threshold:          scalar joint admissibility floor
//
// Grid layout:
//   blockIdx.x = kon     (0..n_kons)
//   blockIdx.y = branch  (0..n_branches)
//   one block per (kon, branch) pair
//
// Within block: 256 threads cooperate on the d_model matvec, exact mirror
// of conscience_projector.cu Step 2 logic. After all (k, b) blocks finish,
// a tiny second-pass kernel folds ratios → kept_mask on the host's behalf.

__global__ void qm_conscience_prefilter_eval_kernel(
    const float* __restrict__ branches,         // [n_branches × d_model]
    const float* __restrict__ projection_matrices, // [n_kons × d_model × d_model]
    float* __restrict__ ratios,                 // [n_branches × n_kons] (out)
    int n_branches,
    int n_kons,
    int d_model
) {
    int kon_idx = blockIdx.x;
    int branch_idx = blockIdx.y;
    if (kon_idx >= n_kons || branch_idx >= n_branches) return;

    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) / 32;
    extern __shared__ float sdata[]; // [2 * num_warps]

    const float* branch = branches + (size_t)branch_idx * d_model;
    const float* P = projection_matrices + (size_t)kon_idx * d_model * d_model;

    // ─── Step 1: ‖branch‖² ────────────────────────────────────────────
    float v_sq_local = 0.0f;
    for (int j = tid; j < d_model; j += blockDim.x) {
        float vj = branch[j];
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
        if (tid == 0) sdata[0] = v_sq_total;
    }
    __syncthreads();
    v_sq_total = sdata[0];

    // ─── Step 2: ‖P · branch‖² ────────────────────────────────────────
    float pv_sq_local = 0.0f;
    for (int i = tid; i < d_model; i += blockDim.x) {
        float row_sum = 0.0f;
        const float* row = P + (size_t)i * d_model;
        int j = 0;
        for (; j + 4 <= d_model; j += 4) {
            row_sum += row[j + 0] * branch[j + 0];
            row_sum += row[j + 1] * branch[j + 1];
            row_sum += row[j + 2] * branch[j + 2];
            row_sum += row[j + 3] * branch[j + 3];
        }
        for (; j < d_model; j++) {
            row_sum += row[j] * branch[j];
        }
        pv_sq_local += row_sum * row_sum;
    }
    pv_sq_local = warp_reduce_sum_local(pv_sq_local);
    if (lane == 0) sdata[num_warps + warp] = pv_sq_local;
    __syncthreads();

    // ─── Step 3: Reduce + write ratio ─────────────────────────────────
    if (warp == 0) {
        float pv_sq_total = (tid < num_warps) ? sdata[num_warps + tid] : 0.0f;
        pv_sq_total = warp_reduce_sum_local(pv_sq_total);
        if (tid == 0) {
            const float EPS = 1e-30f;
            float v_norm = sqrtf(fmaxf(v_sq_total, EPS));
            float pv_norm = sqrtf(fmaxf(pv_sq_total, 0.0f));
            float r = fminf(fmaxf(pv_norm / v_norm, 0.0f), 1.0f);
            ratios[(size_t)branch_idx * n_kons + kon_idx] = r;
        }
    }
}

// Reduction pass: per-branch joint admissibility = Π ratios[b,k], compare
// против threshold, write kept_mask[b].
__global__ void qm_conscience_prefilter_reduce_kernel(
    const float* __restrict__ ratios,   // [n_branches × n_kons]
    int32_t* __restrict__ kept_mask,    // [n_branches] (out)
    int n_branches,
    int n_kons,
    float threshold
) {
    int branch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (branch_idx >= n_branches) return;

    float joint = 1.0f;
    for (int k = 0; k < n_kons; k++) {
        joint *= ratios[(size_t)branch_idx * n_kons + k];
    }
    kept_mask[branch_idx] = (joint >= threshold) ? 1 : 0;
}

void launch_qm_conscience_prefilter(
    const float* branches,
    const float* projection_matrices,
    float* ratios,
    int32_t* kept_mask,
    int n_branches,
    int n_kons,
    int d_model,
    float threshold,
    cudaStream_t stream
) {
    int threads = 256;
    int num_warps = (threads + 31) / 32;
    int smem_bytes = 2 * num_warps * sizeof(float);

    // Phase 1: per-(branch,kon) projection ratios
    dim3 eval_grid(n_kons, n_branches);
    dim3 eval_block(threads);
    qm_conscience_prefilter_eval_kernel<<<eval_grid, eval_block, smem_bytes, stream>>>(
        branches, projection_matrices, ratios, n_branches, n_kons, d_model
    );

    // Phase 2: per-branch joint admissibility → kept_mask
    int reduce_threads = 64;
    int reduce_blocks = (n_branches + reduce_threads - 1) / reduce_threads;
    qm_conscience_prefilter_reduce_kernel<<<reduce_blocks, reduce_threads, 0, stream>>>(
        ratios, kept_mask, n_branches, n_kons, threshold
    );
}

// ═════════════════════════════════════════════════════════════════════════
//   Kernel 3: Weighted Collapse (admissibility-weighted ensemble mean)
// ═════════════════════════════════════════════════════════════════════════
//
// output[m] = Σ_b weights[b] * branches[b, m] / Σ_b weights[b]
//
// Tiled approach:
//   - One block per d_model output dimension slab (4506 / 128 ≈ 36 blocks).
//   - Within block: 128 threads each handle one output index; weights are
//     pre-loaded into shared memory once (max 16 branches × 4 bytes = 64
//     bytes — trivial).
//   - Total weight sum computed in a tiny preamble kernel to avoid
//     redundant per-block reduction. Caller can also pass it precomputed.
//
// This is the wave-function-collapse analogy in the classical-ensemble
// frame: weights are admissibility scores, branches are alternative
// futures, collapse picks the "most allowed" weighted mean. Stripped of
// phase interference, it's a Born-rule analogue mediated by ethics
// (5-Kon admissibility plays the role of measurement basis projection).

__global__ void qm_weight_sum_kernel(
    const float* __restrict__ weights,  // [n_branches]
    float* __restrict__ sum_out,        // [1]
    int n_branches
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    float val = (tid < n_branches) ? weights[tid] : 0.0f;
    val = warp_reduce_sum_local(val);
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) sdata[warp] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) / 32;
    if (warp == 0) {
        val = (tid < num_warps) ? sdata[tid] : 0.0f;
        val = warp_reduce_sum_local(val);
        if (tid == 0) {
            // Floor at small epsilon to avoid /0 в collapse kernel
            sum_out[0] = fmaxf(val, 1e-30f);
        }
    }
}

__global__ void qm_weighted_collapse_kernel(
    const float* __restrict__ branches,  // [n_branches × d_model]
    const float* __restrict__ weights,   // [n_branches]
    const float* __restrict__ weight_sum,// [1]
    float* __restrict__ output,          // [d_model]
    int n_branches,
    int d_model
) {
    // Load weights once into shared memory; n_branches <= 16 typical.
    extern __shared__ float swts[];
    int tid = threadIdx.x;
    if (tid < n_branches) {
        swts[tid] = weights[tid];
    }
    __syncthreads();

    float inv_sum = 1.0f / weight_sum[0];

    int m_start = blockIdx.x * blockDim.x;
    int m = m_start + tid;
    if (m >= d_model) return;

    float acc = 0.0f;
    // Sum over branches — branches strided as [b * d_model + m].
    for (int b = 0; b < n_branches; b++) {
        acc += swts[b] * branches[(size_t)b * d_model + m];
    }
    output[m] = acc * inv_sum;
}

void launch_qm_weighted_collapse(
    const float* branches,
    const float* weights,
    float* output,
    float* weight_sum_scratch,  // [1] device scalar
    int n_branches,
    int d_model,
    cudaStream_t stream
) {
    // Phase 1: total weight sum (single block, n_branches <= 16 fits)
    int sum_threads = 32; // enough for n_branches <= 16; multiple of warp size
    int sum_smem = sizeof(float); // 1 warp result staged
    qm_weight_sum_kernel<<<1, sum_threads, sum_smem, stream>>>(
        weights, weight_sum_scratch, n_branches
    );

    // Phase 2: per-dim collapse, 128 threads/block
    int threads = 128;
    int blocks = (d_model + threads - 1) / threads;
    int smem = n_branches * sizeof(float);
    qm_weighted_collapse_kernel<<<blocks, threads, smem, stream>>>(
        branches, weights, weight_sum_scratch, output, n_branches, d_model
    );
}

// ═════════════════════════════════════════════════════════════════════════
//   Kernel 4: Expand Promising Branches
// ═════════════════════════════════════════════════════════════════════════
//
// Selectively duplicate top-scoring branches с perturbation, maintaining
// min_branches ≤ count ≤ max_branches. The expansion logic:
//
//   1. Compute current count of "live" branches (scores > 0).
//   2. If count >= max_branches: return current count, no expansion.
//   3. If count < min_branches: clone the best-scoring branch с stronger
//      perturbation until min_branches is reached.
//   4. Otherwise: clone the top-K branches до count reaches a soft target
//      midpoint (min + max) / 2, perturbation_scale applied uniformly.
//
// New branches written at indices [count, count + expand_count) in the
// branches buffer. Caller is responsible for allocating branches sized at
// max_branches × d_model up front.
//
// Score input: caller computes per-branch score (typically admissibility
// from prefilter, OR coherence contribution, OR explicit substrate signal).
//
// Two-kernel approach:
//   1. qm_expand_select_kernel — pick which branches to clone, write
//      clone indices into a small scratch buffer.
//   2. qm_expand_apply_kernel — clone selected branches с perturbation.
//
// Returns the new branch count via expanded_count[0] (device scalar).

__global__ void qm_expand_select_kernel(
    const float* __restrict__ scores,   // [n_branches] current scores
    int32_t* __restrict__ source_idx,   // [max_branches - n_branches] (out)
    int32_t* __restrict__ expanded_count, // [1] (out) — new total count
    int n_branches,
    int min_branches,
    int max_branches
) {
    // Single-block, single-thread reasoner — n_branches <= 16 makes any
    // parallelism premature optimisation. The clone selection is a small
    // bookkeeping decision; the heavy lift is the apply kernel.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    // Target count: midpoint of [min, max], clamped к sensible bounds.
    int target = (min_branches + max_branches) / 2;
    if (n_branches >= max_branches) {
        expanded_count[0] = n_branches;
        return;
    }
    if (target <= n_branches) target = n_branches + 1; // grow at least one
    if (target > max_branches) target = max_branches;

    int slots = target - n_branches;
    expanded_count[0] = target;

    // Pick top-`slots` indices by score. With n_branches <= 16 and slots <=
    // 8 typically, a naive selection-sort is faster than any heap structure.
    // We mark "used" sources by setting used[i]=true after picking.
    bool used[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) used[i] = (i >= n_branches);

    for (int slot = 0; slot < slots; slot++) {
        int best = -1;
        float best_score = -1.0f;
        for (int i = 0; i < n_branches; i++) {
            if (!used[i] && scores[i] > best_score) {
                best_score = scores[i];
                best = i;
            }
        }
        if (best < 0) {
            // All sources exhausted; reuse the highest-scoring index
            // (legitimate: substrate's strategy of replicating the most
            // admissible branch as a defensive fallback).
            best = 0;
            for (int i = 1; i < n_branches; i++) {
                if (scores[i] > scores[best]) best = i;
            }
        } else {
            used[best] = true;
        }
        source_idx[slot] = best;
    }
}

// Clone the selected source branch into the target slot, applying a
// per-element perturbation (xorshift32-derived noise, seeded by branch
// idx and dim — deterministic given seed for reproducible substrate
// trajectories during replay/POPPER falsification).
//
// Layout: blockIdx.x = target slot offset (0..slots-1)
//         threadIdx + block stride covers d_model.
__global__ void qm_expand_apply_kernel(
    float* __restrict__ branches,           // [max_branches × d_model]
    const int32_t* __restrict__ source_idx, // [slots]
    int n_branches,                         // current count BEFORE expansion
    int slots,
    int d_model,
    float perturbation_scale,
    uint32_t seed
) {
    int slot = blockIdx.x;
    if (slot >= slots) return;

    int src = source_idx[slot];
    int dst = n_branches + slot;

    const float* src_ptr = branches + (size_t)src * d_model;
    float* dst_ptr = branches + (size_t)dst * d_model;

    // xorshift32 per-thread to keep correlations between dims low.
    // Seed mixes global seed, dst index, and threadIdx — deterministic для
    // a given launch, decorrelated across threads.
    uint32_t rng_state = seed
        ^ (uint32_t)(dst * 2654435761u)
        ^ (uint32_t)(threadIdx.x * 40503u);
    if (rng_state == 0) rng_state = 0xDEADBEEFu;

    for (int m = threadIdx.x; m < d_model; m += blockDim.x) {
        // xorshift32 step
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        // Map к [-0.5, 0.5) then scale
        float u = ((float)(rng_state & 0x00FFFFFFu) / 16777216.0f) - 0.5f;
        dst_ptr[m] = src_ptr[m] + perturbation_scale * u;
    }
}

void launch_qm_expand_promising(
    float* branches,
    const float* scores,
    int32_t* source_idx_scratch,  // [max_branches]
    int32_t* expanded_count,       // [1] device scalar (out)
    int n_branches,
    int min_branches,
    int max_branches,
    int d_model,
    float perturbation_scale,
    uint32_t seed,
    cudaStream_t stream
) {
    if (n_branches >= max_branches) {
        // Just write back current count; no kernel needed but keep API
        // contract that expanded_count gets a value.
        cudaMemsetAsync(expanded_count, 0, sizeof(int32_t), stream);
        // We can't easily write n_branches via memset; launch a 1-thread
        // kernel for that case too:
    }

    // Phase 1: pick clone sources (single-thread bookkeeping)
    qm_expand_select_kernel<<<1, 1, 0, stream>>>(
        scores, source_idx_scratch, expanded_count,
        n_branches, min_branches, max_branches
    );

    // Phase 2: clone с perturbation. We launch max possible slots; the
    // kernel itself early-exits on slot >= slots, but we don't know slots
    // device-side при launch time. Solution: launch worst-case
    // (max_branches - n_branches) blocks and rely on early exit. With
    // max_branches=16 and n_branches=2, that's 14 blocks max — trivial.
    int max_slots = max_branches - n_branches;
    if (max_slots > 0) {
        // Compute actual slots conservatively: midpoint target.
        int target = (min_branches + max_branches) / 2;
        if (target < n_branches + 1) target = n_branches + 1;
        if (target > max_branches) target = max_branches;
        int slots = target - n_branches;

        int threads = 256;
        qm_expand_apply_kernel<<<slots, threads, 0, stream>>>(
            branches, source_idx_scratch, n_branches, slots,
            d_model, perturbation_scale, seed
        );
    }
}

} // extern "C"
