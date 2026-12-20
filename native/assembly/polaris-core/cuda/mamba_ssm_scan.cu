// mamba_ssm_scan.cu — GPU kernels for Mamba/SSM selective scan over time.
//
// Sprint #257 Omega Transition Phase 4.4
//
// Substrate's `mamba_cell.rs` evaluates the selective SSM recurrence
//   h_{t+1} = A_bar(x_t) · h_t  +  B_bar(x_t) · x_t
//   y_t     = C(x_t)    · h_{t+1}  +  D ⊙ x_t
// on CPU via ndarray. For seq_len>1 (replay, batched dream consolidation)
// this is the dominant hot path (see docs/HOT_PATH_AUDIT.md: "SSM scan
// recurrence на every cycle"). At d_state=64, seq_len=128, d_model=4506,
// CPU latency is ~80-120ms per scan, with > 95% of cycles spent in the
// inner per-timestep loop. Target speedup: 10-20×.
//
// This file implements three kernels:
//
//   1. mamba_selective_scan  — full parallel-scan over time using a
//                              Blelloch/Hillis-Steele warp-level prefix
//                              over the per-row recurrence
//                                  h_t = a_t * h_{t-1} + b_t
//                              with selective (input-dependent) (a_t, b_t).
//                              A is assumed diagonal — every d_state lane is
//                              an independent linear recurrence, so the scan
//                              decomposes perfectly across d_state.
//   2. mamba_discretize      — ZOH discretization A_bar = exp(dt * A_log)
//                              per row, fused with B_bar = dt * B if desired.
//   3. mamba_state_update    — single-timestep state update fusion for the
//                              online-inference fast path (seq_len == 1).
//
// Design choice — diagonal A:
// ----------------------------
// Substrate's `MambaCell::a_log` is `Array1<f32>` (diagonal, one scalar per
// d_inner channel). Mamba / Mamba-2 published variants all keep A diagonal
// (state-space duality theorem; full A buys ε predictive gain but costs
// O(d_state²) per step). We exploit this aggressively:
//   - Each (row, state) pair is an independent scalar recurrence.
//   - Total independent scans = d_inner * d_state.
//   - With d_inner = 2*d_model ≈ 9012 и d_state = 64, that's ~577k scans.
//   - One block per row × state-tile (32 lanes packed in a warp).
//
// Block layout:
//   gridDim  = (d_state, d_inner)            — one row,col per block
//   blockDim = 128 threads (4 warps)         — cooperate on seq_len scan
//   sm_per_block = 4 * sizeof(float) * 2 ≈ 32 bytes
//
// Within a block, the seq_len axis is tiled in chunks of blockDim. For
// chunk-size > blockDim, we do a sequential carry between chunks (single
// register, free), so the kernel handles arbitrary seq_len.
//
// Warp-level parallel scan: Hillis-Steele on the linear-recurrence pair
// (a_running, b_running) using the well-known affine composition rule
//   (a₁, b₁) ⊕ (a₂, b₂) = (a₁*a₂, a₂*b₁ + b₂)
// which is associative — exactly what scan needs.
//
// Numerical notes:
//   - A_bar = exp(dt * A) with A < 0 ⇒ a ∈ (0, 1] ⇒ scan never amplifies.
//     This is the structural reason selective SSM is numerically stable
//     unlike vanilla RNN: a_running ≤ 1 always, so b_running stays bounded.
//   - FP32 throughout. BF16 would lose too much precision in long scans
//     (cumulative product of a's loses bits per step). Mamba reference
//     impl (Tri Dao) keeps the scan in FP32 even when surrounding GEMMs
//     are BF16; we follow that.
//   - fast_expf used for discretization (ex2.approx) — sufficient for SSM,
//     where dt*A is bounded in [-some, 0] и the discretization is itself
//     an approximation.
//
// Bridge note (Dr. Korchagin debate, see report):
// Korchagin pushed for persistent register-tile blocks (one block streams
// the whole seq_len in registers, max occupancy with reuse). I chose
// warp-level Hillis-Steele because:
//   - seq_len varies widely (1..256) — registers would be wasted for short.
//   - The chunk-and-carry pattern lets us trade register pressure for
//     bandwidth at runtime, which suits substrate's mixed workload.
//   - cooperative_groups would be cleanest, but adds a 4-line dep we
//     don't otherwise pull. Plain __shfl_sync covers Blelloch fine on Ada.

#include <cuda_runtime.h>
#include <cstdint>

// ─── Forward-declared local utilities ────────────────────────────────────
// Mirror of polaris_kernels.cu's warp_reduce_sum and fast_expf; redeclared
// here as _local to avoid linker collisions when nvcc compiles each .cu
// independently (the polaris_kernels copies are in a different translation
// unit's extern "C" block).
__device__ __forceinline__ float fast_expf_local(float x) {
    const float LOG2E = 1.4426950408889634f;
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

__device__ __forceinline__ float warp_reduce_sum_local(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// Affine-composition Hillis-Steele inclusive scan over the warp.
// Given each lane's (a, b), computes per-lane the running pair
//   (A_l, B_l) = ⊕_{k=0..l} (a_k, b_k)
// where ⊕ is (a1,b1) ⊕ (a2,b2) = (a1*a2, a2*b1 + b2). Associativity is
// what makes scan parallelizable. Output overwrites a, b in-place.
//
// 5 shuffle rounds for a full 32-lane warp; matched style of warp_reduce.
__device__ __forceinline__ void warp_inclusive_affine_scan(
    float& a, float& b
) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        // Pull neighbor (a_n, b_n) from `lane - offset` if exists.
        float a_n = __shfl_up_sync(0xFFFFFFFF, a, offset);
        float b_n = __shfl_up_sync(0xFFFFFFFF, b, offset);
        if (lane >= offset) {
            // Compose: new = neighbor ⊕ current
            // (a_n, b_n) ⊕ (a, b) = (a_n*a, a*b_n + b)
            float new_a = a_n * a;
            float new_b = a * b_n + b;
            a = new_a;
            b = new_b;
        }
    }
}

extern "C" {

// ═══════════════════════════════════════════════════════════════════════
// Kernel: mamba_discretize  (ZOH per-element)
// ═══════════════════════════════════════════════════════════════════════
//
// Computes A_bar[i] = exp(dt[i] * A_log[i])  (element-wise, i ∈ [0, n))
//
// In substrate, A_log holds the (negative) continuous log-diagonal entries
// and dt is the selective (input-dependent) step size, sized per d_inner row.
// For batched calls (B timesteps × d_inner rows), set n = B * d_inner and
// stride accordingly on the host side; this kernel just sees a flat array.
//
// Trivial elementwise op, but factored out so substrate can call it
// independently when it wants A_bar materialized (e.g. for diagnostics).
__global__ void mamba_discretize_kernel(
    const float* __restrict__ A_log,
    const float* __restrict__ dt,
    float* __restrict__ A_bar,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    A_bar[idx] = fast_expf_local(dt[idx] * A_log[idx]);
}

void launch_mamba_discretize(
    const float* A_log,
    const float* dt,
    float* A_bar,
    int n,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    mamba_discretize_kernel<<<blocks, threads, 0, stream>>>(
        A_log, dt, A_bar, n
    );
}

// ═══════════════════════════════════════════════════════════════════════
// Kernel: mamba_state_update  (single-step fused)
// ═══════════════════════════════════════════════════════════════════════
//
// Online inference fast-path. For seq_len == 1 the parallel-scan overhead
// (lane setup, shuffle rounds, carry buffer) is pure waste; this kernel
// does the obvious one-shot:
//
//   h_new[i, j] = A_bar[i, j] * h[i, j] + Bx[i, j]
//
// Layout: h, A_bar, Bx flattened [d_inner * d_state] row-major.
// One thread per element. Total threads = d_inner * d_state. For substrate
// (d_inner≈9012, d_state=16 default ⇒ 144k threads) this is a single-launch
// elementwise op; trivially compute-bound on bandwidth at this size.
__global__ void mamba_state_update_kernel(
    float* __restrict__ h,             // [d_inner * d_state] in-place
    const float* __restrict__ A_bar,   // [d_inner * d_state]
    const float* __restrict__ Bx,      // [d_inner * d_state]  (B*x precomputed)
    int n                              // d_inner * d_state
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    h[idx] = A_bar[idx] * h[idx] + Bx[idx];
}

void launch_mamba_state_update(
    float* h,
    const float* A_bar,
    const float* Bx,
    int d_state,
    cudaStream_t stream
) {
    // Note: signature in the spec takes d_state alone, but the kernel needs
    // total count. We accept d_state as the full elementwise dim that the
    // caller wants to update; substrate's bridge will pass d_inner*d_state.
    int n = d_state;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    mamba_state_update_kernel<<<blocks, threads, 0, stream>>>(
        h, A_bar, Bx, n
    );
}

// ═══════════════════════════════════════════════════════════════════════
// Kernel: mamba_selective_scan  (parallel scan over time)
// ═══════════════════════════════════════════════════════════════════════
//
// The heavy hitter. Performs the full Mamba selective SSM scan over the
// time dimension, then computes the output projection y_t = C·h_t + D·x_t.
//
// Inputs (all device pointers, FP32):
//   A_bar_t  [seq_len × d_inner × d_state]  — discretized A per timestep
//   B_bar_t  [seq_len × d_inner × d_state]  — discretized B per timestep
//                                              (already multiplied by x_t,
//                                              i.e. caller passes B·x_t · dt;
//                                              ⇒ Bx_t below)
//   C_t      [seq_len × d_state]            — selective output projection
//   D        [d_inner]                      — diagonal skip
//   x        [seq_len × d_inner]            — pre-projection input
//                                              (the same x_t used to form Bx)
//   h_init   [d_inner × d_state]            — h_0
//
// Outputs:
//   y        [seq_len × d_inner]            — output sequence
//   h_final  [d_inner × d_state]            — h_T  (for next batch)
//
// Block layout:
//   gridDim  = (d_state, d_inner)        — one block per (channel, state)
//   blockDim = 128 (4 warps) by default
//
// Algorithm per block (each block owns one scalar recurrence over time):
//   1. Load A_bar_t[t, i, j] and Bx_t[t, i, j] for t in this thread's tile.
//   2. Warp-level affine inclusive scan over lanes to get running (a, b).
//   3. Combine with running carry from previous chunk: (carry_a, carry_b).
//      The first lane composes its (a, b) с (prev_carry_a, prev_carry_b)
//      then re-broadcasts via __shfl_sync within the warp; we then update
//      all lanes in one shuffle round.
//   4. Across warps: warp 0 writes its last lane's (a, b) to shared mem,
//      __syncthreads, warp 1 picks it up as its carry, etc. (sequential
//      across warps but parallel within — Blelloch-style hierarchical).
//   5. After the scan, each lane holds h_t = (running_a * h_init) + running_b
//      — but only for the time-step it owns. Write to per-time buffer in
//      shared memory; the next phase computes y_t = C·h_t (gather-reduce
//      over d_state via __syncthreads и cross-block atomicAdd, since the
//      C·h dot product spans state lanes which live in different blocks).
//
// Cross-state reduction strategy for C·h_t:
//   Each block holds one (i, j) of h over all t — so we need to sum across
//   blocks along axis j. To avoid expensive global reductions, we structure
//   the launch as:
//     - Phase A: scan kernel writes h_t[i, j] to a [seq_len × d_inner × d_state]
//                 buffer (h_scan_buf).
//     - Phase B: a separate reduction kernel computes
//                 y_t[i] = Σ_j C_t[j] * h_scan_buf[t, i, j]  +  D[i] * x_t[i]
//                 with one block per (t, i_tile), threads cooperating along j.
//
// This split costs one extra global buffer (seq_len*d_inner*d_state floats),
// but keeps both kernels simple, coalesced, and trivially parallel — which
// matters more than the buffer for substrate's sizes (typical:
// 128 * 9012 * 16 = ~74 MB scratch при d_state=16, ~295 MB при d_state=64;
// on 8 GB Ada, both fit easily for typical replay).
//
// Phase-A kernel: scan per (i, j).
__global__ void mamba_scan_phase_a(
    const float* __restrict__ A_bar_t,   // [seq_len * d_inner * d_state]
    const float* __restrict__ Bx_t,      // [seq_len * d_inner * d_state]
    const float* __restrict__ h_init,    // [d_inner * d_state]
    float* __restrict__ h_scan_buf,      // [seq_len * d_inner * d_state]
    float* __restrict__ h_final,         // [d_inner * d_state]
    int seq_len,
    int d_inner,
    int d_state
) {
    int j = blockIdx.x;        // state lane
    int i = blockIdx.y;        // d_inner row
    if (j >= d_state || i >= d_inner) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;

    // Carry (a_run, b_run) across chunks. After processing each chunk
    // (of blockDim.x timesteps), carry holds the running scan to that point.
    float carry_a = 1.0f;                          // identity for ⊕ in 'a'
    float carry_b = h_init[i * d_state + j];       // h_init as initial 'b'
    // Rationale: applying ⊕ with (1, h_init) к first chunk's (a₁, b₁) gives
    // (a₁, a₁*h_init + b₁) = (a₁, h_1) — exactly the recurrence's first step.

    // Shared mem for inter-warp carries within a chunk.
    extern __shared__ float sdata[];   // [2 * num_warps] for (a_w, b_w)

    // Strided indexing helpers (row-major: [t][i][j])
    auto idx3 = [=] __device__ (int t) {
        return ((size_t)t * d_inner + i) * d_state + j;
    };

    int t_chunk_start = 0;
    while (t_chunk_start < seq_len) {
        int t = t_chunk_start + tid;
        bool active = (t < seq_len);

        // Load per-lane (a, b)
        float a = active ? A_bar_t[idx3(t)] : 1.0f;   // identity in 'a'
        float b = active ? Bx_t   [idx3(t)] : 0.0f;   // identity in 'b'

        // ─── Step 1: warp-level inclusive scan ───
        warp_inclusive_affine_scan(a, b);

        // ─── Step 2: hand off last lane of warp into shared mem ───
        if (lane == 31) {
            sdata[2*warp + 0] = a;
            sdata[2*warp + 1] = b;
        }
        __syncthreads();

        // ─── Step 3: warp 0 computes exclusive scan over warp-tails ───
        // (sequential — at most num_warps iterations, num_warps ≤ 4 here)
        if (warp == 0 && lane == 0) {
            float acc_a = 1.0f;
            float acc_b = 0.0f;
            for (int w = 0; w < num_warps; w++) {
                float wa = sdata[2*w + 0];
                float wb = sdata[2*w + 1];
                // exclusive: store BEFORE composing
                sdata[2*w + 0] = acc_a;
                sdata[2*w + 1] = acc_b;
                // compose: acc = acc ⊕ (wa, wb)
                float new_a = acc_a * wa;
                float new_b = wa * acc_b + wb;
                acc_a = new_a;
                acc_b = new_b;
            }
            // acc now holds the chunk-total (a, b) — used as next carry.
            // Stash it in slot [2*num_warps : 2*num_warps+1].
            sdata[2*num_warps + 0] = acc_a;
            sdata[2*num_warps + 1] = acc_b;
        }
        __syncthreads();

        // ─── Step 4: combine each lane's (a, b) с its warp's prefix ───
        float warp_pref_a = sdata[2*warp + 0];
        float warp_pref_b = sdata[2*warp + 1];
        // (warp_pref_a, warp_pref_b) ⊕ (a, b) = (warp_pref_a * a, a*warp_pref_b + b)
        float full_a = warp_pref_a * a;
        float full_b = a * warp_pref_b + b;

        // ─── Step 5: combine с the across-chunk carry ───
        // (carry_a, carry_b) ⊕ (full_a, full_b)
        float h_t_a = carry_a * full_a;          // unused after compose
        float h_t_b = full_a * carry_b + full_b; // == h_t
        (void)h_t_a;

        // h_t = (a_running * h_init) + b_running has been rolled into h_t_b
        // because we initialized carry с (1, h_init). So h_t_b IS h_t.
        if (active) {
            h_scan_buf[idx3(t)] = h_t_b;
        }

        // ─── Step 6: pull next-chunk carry from sdata, advance ───
        float chunk_a = sdata[2*num_warps + 0];
        float chunk_b = sdata[2*num_warps + 1];
        // new carry = old carry ⊕ chunk total
        float new_carry_a = carry_a * chunk_a;
        float new_carry_b = chunk_a * carry_b + chunk_b;
        carry_a = new_carry_a;
        carry_b = new_carry_b;

        t_chunk_start += blockDim.x;
        __syncthreads();   // sdata reuse on next iter
    }

    // ─── Final state write ───
    // After all chunks, carry_b holds h_T for this (i, j). Lane 0 writes.
    if (tid == 0) {
        h_final[i * d_state + j] = carry_b;
    }
}

// Phase-B kernel: y_t[i] = Σ_j C_t[j] * h_scan_buf[t, i, j]  + D[i] * x_t[i]
//
// One block per (t, i). Threads cooperate on the d_state-axis reduction.
// For typical d_state ≤ 128, blockDim = 128 gives one thread per j (or 1
// per j-pair) with a warp_reduce_sum finisher.
__global__ void mamba_scan_phase_b(
    const float* __restrict__ h_scan_buf, // [seq_len * d_inner * d_state]
    const float* __restrict__ C_t,        // [seq_len * d_state]
    const float* __restrict__ D,          // [d_inner]
    const float* __restrict__ x,          // [seq_len * d_inner]
    float* __restrict__ y,                // [seq_len * d_inner]
    int seq_len,
    int d_inner,
    int d_state
) {
    int i = blockIdx.x;       // d_inner row
    int t = blockIdx.y;       // timestep
    if (i >= d_inner || t >= seq_len) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    extern __shared__ float sdata[];   // [num_warps]

    const float* h_row = h_scan_buf + ((size_t)t * d_inner + i) * d_state;
    const float* C_row = C_t + (size_t)t * d_state;

    // Dot product C_t · h_t[i, :]
    float dot = 0.0f;
    for (int j = tid; j < d_state; j += blockDim.x) {
        dot += C_row[j] * h_row[j];
    }

    // Warp reduce
    dot = warp_reduce_sum_local(dot);
    if (lane == 0) sdata[warp] = dot;
    __syncthreads();

    // Final reduce in warp 0
    if (warp == 0) {
        float v = (tid < num_warps) ? sdata[tid] : 0.0f;
        v = warp_reduce_sum_local(v);
        if (tid == 0) {
            // Add skip connection: D[i] * x_t[i]
            float skip = D[i] * x[(size_t)t * d_inner + i];
            y[(size_t)t * d_inner + i] = v + skip;
        }
    }
}

// ─── Combined launcher ───────────────────────────────────────────────────
//
// Two-phase launch. The scratch buffer h_scan_buf must be pre-allocated by
// the caller (Rust side) — sized [seq_len * d_inner * d_state] floats.
// Substrate's cuda_bridge.rs will own its lifetime tied to a workspace
// arena (same pattern as the conscience_projector `scratch`).
//
// Signature differs from the original spec (added h_scan_buf и Bx_t in
// place of separate B & x because the discretization+input fold-in is more
// naturally done on the Rust side as a single elementwise pass — substrate
// can either call launch_mamba_discretize first to produce A_bar and then
// do `Bx = dt * B * x` in one fused elementwise kernel, or precompute on
// CPU for short sequences). The bridge will document this contract.
void launch_mamba_selective_scan(
    const float* A_bar_t,    // [seq_len * d_inner * d_state]
    const float* Bx_t,       // [seq_len * d_inner * d_state]
    const float* C_t,        // [seq_len * d_state]
    const float* D,          // [d_inner]
    const float* x,          // [seq_len * d_inner]
    const float* h_init,     // [d_inner * d_state]
    float*       h_scan_buf, // [seq_len * d_inner * d_state] scratch
    float*       y,          // [seq_len * d_inner]
    float*       h_final,    // [d_inner * d_state]
    int seq_len,
    int d_inner,
    int d_state,
    cudaStream_t stream
) {
    // ─── Phase A: parallel scan over time ───
    // blockDim chosen as 128 (4 warps): hides shuffle latency, fits 4-warp
    // chunk-and-carry pattern, and at d_inner=9012 × d_state=64 ≈ 577k blocks
    // we have plenty of parallelism even при tiny blockDim.
    int threads_a = 128;
    int num_warps_a = (threads_a + 31) / 32;
    int smem_a = (2 * num_warps_a + 2) * sizeof(float);   // +2 for chunk-total slot
    dim3 grid_a(d_state, d_inner, 1);
    mamba_scan_phase_a<<<grid_a, threads_a, smem_a, stream>>>(
        A_bar_t, Bx_t, h_init, h_scan_buf, h_final,
        seq_len, d_inner, d_state
    );

    // ─── Phase B: per-(t, i) output reduction ───
    // Block size sized к d_state: for typical d_state ≤ 128, threads = 128
    // gives one j per thread с trivial warp reduce. For d_state > 128 the
    // strided loop in the kernel handles it.
    int threads_b = (d_state >= 128) ? 128 : ((d_state + 31) / 32) * 32;
    if (threads_b < 32) threads_b = 32;
    int num_warps_b = (threads_b + 31) / 32;
    int smem_b = num_warps_b * sizeof(float);
    dim3 grid_b(d_inner, seq_len, 1);
    mamba_scan_phase_b<<<grid_b, threads_b, smem_b, stream>>>(
        h_scan_buf, C_t, D, x, y,
        seq_len, d_inner, d_state
    );
}

} // extern "C"
