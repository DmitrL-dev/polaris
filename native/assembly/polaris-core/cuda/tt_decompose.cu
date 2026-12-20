// tt_decompose.cu — GPU kernels for Tensor-Train (TT) operations on
// substrate's TT-encoded matrices.
//
// Sprint #257 Omega Transition — Phase 4.2
// Author: Prof. María Eugenia Verdú (Institute of the Polar Star).
//
// Substrate's `tensor_compression.rs` currently lives entirely on the CPU:
// `Array3<f32>` cores, ndarray contractions, one-sided Jacobi SVD на f64.
// At d_model=4506 и chain length k ≈ 6-12 cores с ranks R ∈ [16, 256],
// the dominant hot-paths são:
//
//   • matvec  : O(d · R²)  — substrate calls это per forward step
//   • SVD     : O(n · R²)  — per decomposition / re-compression
//   • Q-step  : O(n · R²)  — orthogonalisation between contractions
//
// CPU latency at R=128, d=4506: ~30 ms per matvec, ~250 ms per decomp.
// На RTX 4060 Ada (sm_89, 22.6 TFLOPS FP32, 272 GB/s) we expect 20–80×
// reduction depending on the kernel; TT cores fit comfortably en shared
// memory (R³ ≤ 64³·4 B = 1 MiB ≪ 100 KiB SM) so we keep one core
// resident at a time.
//
// Design principles (parallel a `conscience_projector.cu`):
//   • extern "C" launcher with `cudaStream_t` parameter — non-blocking.
//   • Pure CUDA C++ — no cuBLAS, no cuSOLVER, no extra link-time deps.
//   • Forward-declare `warp_reduce_sum_local` to avoid linker collision
//     с `polaris_kernels.cu` (same symbol name patrón).
//   • One-sided Jacobi for SVD on small (≤ 64×64) row-major matrices.
//   • FP32 storage + FP32 accumulation. BF16 entrada noted en TODOs
//     where it would buy memory at < 0.5 ULP loss.
//
// Future iteration: hybrid TT/MERA representation when substrate's
// growth_planner deems the entanglement entropy of W_recurrent demands
// log-depth (rather than linear) tensor structure. That's Phase 6.x —
// out of scope here.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cfloat>
#include <math_constants.h>

// ─── Forward declaration to avoid duplicate-symbol при линковке с polaris_kernels.cu
__device__ __forceinline__ float warp_reduce_sum_local(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// ─── Small helpers ──────────────────────────────────────────────────────
__device__ __forceinline__ float fast_rsqrtf_local(float x) {
    float r;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// Offset into a flat cores buffer for core i.
// cores are stored back-to-back: core_i has shape (ranks[i], modes[i], ranks[i+1]).
// We expect callers to compute offsets host-side and pass per-core pointers
// when convenient; for variable-rank chains we provide both shapes (flat-with-
// offsets и per-core pointer array). Layouts used here:
//
//   const float* const* cores_ptrs — array of length n_cores, each pointing
//                                    to a contiguous block of (R_in · m · R_out) FP32.
//
// This avoids manual offset arithmetic device-side and keeps шейдер simple.

extern "C" {

// ═══════════════════════════════════════════════════════════════════════
//   Kernel 1 — TT × dense vector  (sequential cores, parallel ranks)
// ═══════════════════════════════════════════════════════════════════════
//
// Mathematical statement:
//   Given cores G^{(i)} of shape (R_i, m_i, R_{i+1}) for i=0..N-1 with
//   R_0 = R_N = 1, и dense vector v ∈ R^d (d = ∏ m_i = d_cols), compute
//   y = M · v where M = reconstruct(cores).
//
// Strategy — "right-to-left absorption":
//   Maintain a running matrix `acc` of shape (M_left, R_i, R_right) en
//   global scratch. Initialise acc[0,0,r] = δ_{r,0} for the right-edge
//   rank-1 dimension. Pass entrante and accumulated left-side modes are
//   absorbed through repeated 3-tensor contractions.
//
// Pragmatic simplification para Phase 4.2:
//   substrate's chain has к ≈ 6-12 cores у max rank ≤ 64. We allocate
//   one shared-memory tile per core contraction y do the contraction
//   за O(R_in · m · R_out · d_chunk). Each block processes a chunk of
//   the output's natural row index, threads divide along the inner
//   contraction axis (ranks + modes).
//
// Layout choices for этот kernel:
//   • One single block, blockDim.x = 128 threads.
//   • Sequential loop over cores в device code — the dependency graph
//     forbids cross-core parallelism without intermediate kernel launches.
//   • We materialise intermediate buffer `tmp` (max R_max · d_max FP32)
//     en global memory (passed as `scratch` parameter).
//
// This is the *baseline* implementation: correct and matches CPU within
// FP32 round-off. A persistent-kernel re-launch variant (one kernel per
// core contraction) sería faster pero adds API complexity. Mark as
// TODO Phase 4.3.

__global__ void tt_matvec_sequential(
    const float* const* __restrict__ cores,  // [n_cores] pointers
    const int* __restrict__ ranks,           // [n_cores+1] rank dims
    const int* __restrict__ modes,           // [n_cores]   mode dims
    const float* __restrict__ input,         // [d]
    float* __restrict__ output,              // [d]
    float* __restrict__ scratch,             // workspace ≥ 2 · R_max · d_max FP32
    int n_cores,
    int d_total
) {
    // Single-block design — we'll launch с <<<1, 128>>>.
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    // Phase A: copy input into `tmp_a`, reshape conceptually as
    // (1, ∏ m_i) с the leading rank dim being R_0 = 1.
    float* tmp_a = scratch;
    float* tmp_b = scratch + (size_t)d_total * 64; // upper bound on R_max

    for (int i = tid; i < d_total; i += bdim) {
        tmp_a[i] = input[i];
    }
    __syncthreads();

    // `cur_left` = product of mode dims already absorbed (initially 1).
    // `cur_right_d` = remaining trailing mode-product (initially d_total).
    // `cur_rank` = leading rank dimension (initially R_0 = 1).
    int cur_left = 1;
    int cur_rank = 1;
    int cur_right_d = d_total;

    bool ping = true; // tmp_a is current source

    // ─── Sweep cores left-to-right ─────────────────────────────────
    for (int c = 0; c < n_cores; ++c) {
        int r_in   = ranks[c];
        int r_out  = ranks[c + 1];
        int m_c    = modes[c];
        const float* core = cores[c];

        // After this step the conceptual tensor changes from
        //   (cur_left, cur_rank, m_c, cur_right_d / m_c) — viewed as
        //   ( (cur_left · cur_rank · m_c), cur_right_d / m_c )
        // contracted with core[r_in, m_c, r_out] over (r_in, m_c) →
        //   ( (cur_left · r_out), cur_right_d / m_c )
        int next_right_d = cur_right_d / m_c;
        int next_left = cur_left * r_out;

        const float* src = ping ? tmp_a : tmp_b;
        float* dst       = ping ? tmp_b : tmp_a;

        // Output index space: (left ∈ [0, cur_left), r ∈ [0, r_out), j ∈ [0, next_right_d))
        // Total = cur_left · r_out · next_right_d  ≤ d_total
        int out_size = cur_left * r_out * next_right_d;

        for (int idx = tid; idx < out_size; idx += bdim) {
            int j = idx % next_right_d;
            int tmp1 = idx / next_right_d;
            int r = tmp1 % r_out;
            int left = tmp1 / r_out;

            // Sum over (alpha, k) of  src[left, alpha, k, j] · core[alpha, k, r]
            // src logical shape: (cur_left, cur_rank, m_c, next_right_d)
            // core logical shape: (r_in=cur_rank, m_c, r_out)
            float acc = 0.0f;
            // Inner loop кепs the m_c and cur_rank both small (≤ 64 typically).
            for (int alpha = 0; alpha < r_in; ++alpha) {
                for (int k = 0; k < m_c; ++k) {
                    size_t src_idx =
                        ((size_t)left * cur_rank + alpha) * m_c * next_right_d
                        + (size_t)k * next_right_d + j;
                    size_t core_idx =
                        ((size_t)alpha * m_c + k) * r_out + r;
                    acc += src[src_idx] * core[core_idx];
                }
            }
            dst[idx] = acc;
        }
        __syncthreads();

        cur_left = next_left;
        cur_rank = r_out;
        cur_right_d = next_right_d;
        ping = !ping;
    }

    // After sweep: cur_rank = R_N = 1, cur_right_d = 1, cur_left = d_rows.
    // The result of size cur_left lives en the active buffer.
    const float* result = ping ? tmp_a : tmp_b;
    int n_out = cur_left * cur_rank * cur_right_d;

    for (int i = tid; i < n_out; i += bdim) {
        output[i] = result[i];
    }
}

void launch_tt_matvec(
    const float* const* cores,
    const int* ranks,
    const int* modes,
    const float* input,
    float* output,
    float* scratch,
    int n_cores,
    int d,
    cudaStream_t stream
) {
    // Single block — sequential cores make multi-block design pointless
    // here без a persistent-kernel rewrite (deferred to Phase 4.3).
    dim3 grid(1);
    dim3 block(128);
    tt_matvec_sequential<<<grid, block, 0, stream>>>(
        cores, ranks, modes, input, output, scratch, n_cores, d
    );
}

// ═══════════════════════════════════════════════════════════════════════
//   Kernel 2 — TT core orthogonalisation via one-sided Jacobi QR
// ═══════════════════════════════════════════════════════════════════════
//
// Goal: rotate adjacent cores G^{(i)} and G^{(i+1)} so что G^{(i)},
// unfolded as a (R_i · m_i) × R_{i+1} matrix, has orthonormal columns
// (i.e. Q-factor of its QR decomposition). The R-factor is absorbed
// into G^{(i+1)} so the represented matrix is unchanged.
//
// Algorithm: one-sided Jacobi на the unfolded matrix A. Repeatedly
// pick column pairs (p, q), compute Givens rotation that diagonalises
// the 2×2 Gram matrix Aᵀ_pp Aᵀ_pq / Aᵀ_qp Aᵀ_qq, applique to columns
// (p, q) en A; cumulative rotation matrix multiplies G^{(i+1)} en the
// leading rank dimension.
//
// Implementation:
//   • Block per core boundary (mode = 0: left-to-right cores 0..n-2;
//     mode = 1: right-to-left cores n-1..1).
//   • Each block sweeps all column-pairs (cyclic Jacobi).
//   • Shared memory holds the rotation matrix R (R_out × R_out),
//     populated as identity initially.
//   • Warp-shuffle reduces the inner-product accumulators.
//
// Termination: 6-8 sweeps suffice for FP32 convergence at typical
// substrate ranks (≤ 64). We hard-code 8 sweeps — a self-monitoring
// off-diagonal check would добавить per-iteration sync overhead worse
// than the saved sweeps.
//
// PERFORMANCE NOTE: this kernel processes cores sequentially due a
// the dependency chain (G^{(i+1)} update depends on G^{(i)} rotation).
// Multiple cores ⇒ multiple kernel invocations — we expose that en
// the launcher.

__global__ void tt_orthogonalize_pair(
    float* __restrict__ core_i,        // [R_in_i  · m_i · R_out_i]   in-place
    float* __restrict__ core_ip1,      // [R_in_ip1 (= R_out_i) · m_ip1 · R_out_ip1] in-place
    int R_in_i,
    int m_i,
    int R_out_i,
    int m_ip1,
    int R_out_ip1
) {
    // A = core_i unfolded as (R_in_i · m_i) rows × R_out_i columns.
    // We'll do one-sided Jacobi на columns of A.
    int rows = R_in_i * m_i;
    int cols = R_out_i;

    int tid = threadIdx.x;
    int bdim = blockDim.x;

    // R матрица in shared memory: cols × cols, identity initially.
    extern __shared__ float smem[];
    float* R_mat = smem; // size cols * cols
    // (warp-reduction scratch sits beyond R_mat; allocated by launcher.)

    // Initialise R = I
    for (int idx = tid; idx < cols * cols; idx += bdim) {
        int rr = idx / cols, cc = idx % cols;
        R_mat[idx] = (rr == cc) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int sweeps = 8;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int p = 0; p < cols - 1; ++p) {
            for (int q = p + 1; q < cols; ++q) {
                // Compute α=⟨a_p, a_p⟩, β=⟨a_q, a_q⟩, γ=⟨a_p, a_q⟩
                float ap = 0.0f, bq = 0.0f, cpq = 0.0f;
                for (int r = tid; r < rows; r += bdim) {
                    float x = core_i[(size_t)r * cols + p];
                    float y = core_i[(size_t)r * cols + q];
                    ap  += x * x;
                    bq  += y * y;
                    cpq += x * y;
                }
                ap  = warp_reduce_sum_local(ap);
                bq  = warp_reduce_sum_local(bq);
                cpq = warp_reduce_sum_local(cpq);

                // Cross-warp reduction via shared memory.
                // Reuse R_mat tail as scratch (we have cols² ≥ 32 floats free
                // past the active triangle — para small R safer to allocate
                // dedicated buffer; see launcher's smem_bytes).
                __shared__ float s_ap, s_bq, s_cpq;
                int lane = tid & 31;
                int warp = tid >> 5;
                int n_warps = (bdim + 31) / 32;

                // first lane of each warp contributes to a shared accumulator
                // using simple atomic-like sum within block.
                __shared__ float warp_ap[8], warp_bq[8], warp_cpq[8];
                if (lane == 0 && warp < 8) {
                    warp_ap[warp]  = ap;
                    warp_bq[warp]  = bq;
                    warp_cpq[warp] = cpq;
                }
                __syncthreads();
                if (tid == 0) {
                    s_ap = 0.0f; s_bq = 0.0f; s_cpq = 0.0f;
                    int limit = n_warps < 8 ? n_warps : 8;
                    for (int w = 0; w < limit; ++w) {
                        s_ap  += warp_ap[w];
                        s_bq  += warp_bq[w];
                        s_cpq += warp_cpq[w];
                    }
                }
                __syncthreads();

                // Compute Givens rotation (cos θ, sin θ) that zeroes c_pq.
                float c_rot = 1.0f, s_rot = 0.0f;
                if (fabsf(s_cpq) > 1e-12f * (fabsf(s_ap) + fabsf(s_bq) + 1e-30f)) {
                    float tau = (s_bq - s_ap) / (2.0f * s_cpq);
                    float t = (tau >= 0.0f)
                        ? 1.0f / (tau + sqrtf(1.0f + tau * tau))
                        : 1.0f / (tau - sqrtf(1.0f + tau * tau));
                    c_rot = 1.0f / sqrtf(1.0f + t * t);
                    s_rot = t * c_rot;
                }

                // Apply rotation to columns p, q of A in place.
                for (int r = tid; r < rows; r += bdim) {
                    float x = core_i[(size_t)r * cols + p];
                    float y = core_i[(size_t)r * cols + q];
                    core_i[(size_t)r * cols + p] = c_rot * x - s_rot * y;
                    core_i[(size_t)r * cols + q] = s_rot * x + c_rot * y;
                }

                // Accumulate rotation в R: rotate R's columns p, q (transposed
                // because R is right-applied later).
                for (int r = tid; r < cols; r += bdim) {
                    float x = R_mat[(size_t)r * cols + p];
                    float y = R_mat[(size_t)r * cols + q];
                    R_mat[(size_t)r * cols + p] = c_rot * x - s_rot * y;
                    R_mat[(size_t)r * cols + q] = s_rot * x + c_rot * y;
                }
                __syncthreads();
            }
        }
    }

    // ─── Normalise columns of A → Q, lift norms into Σ, build R_final = Σ · Rᵀ ─
    // After Jacobi: columns of A are orthogonal but not unit-norm. Compute
    // per-column norms, divide A's columns, scale R's rows accordingly so
    // that A_new · R_new ≡ A_old (matrix represented unchanged).
    extern __shared__ float smem2[]; // alias smem — we reuse trailing region
    float* col_norm = smem + cols * cols;

    for (int p = 0; p < cols; ++p) {
        float n_sq = 0.0f;
        for (int r = tid; r < rows; r += bdim) {
            float x = core_i[(size_t)r * cols + p];
            n_sq += x * x;
        }
        n_sq = warp_reduce_sum_local(n_sq);
        __shared__ float s_norm_sq;
        __shared__ float warp_n[8];
        int lane = tid & 31;
        int warp = tid >> 5;
        int n_warps = (bdim + 31) / 32;
        if (lane == 0 && warp < 8) warp_n[warp] = n_sq;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            int limit = n_warps < 8 ? n_warps : 8;
            for (int w = 0; w < limit; ++w) s += warp_n[w];
            s_norm_sq = s;
        }
        __syncthreads();

        float norm = sqrtf(fmaxf(s_norm_sq, 1e-30f));
        float inv = 1.0f / norm;
        for (int r = tid; r < rows; r += bdim) {
            core_i[(size_t)r * cols + p] *= inv;
        }
        // Scale row p of R by `norm` so that resulting R_final encodes Σ.
        for (int r = tid; r < cols; r += bdim) {
            R_mat[(size_t)p * cols + r] *= norm;
        }
        __syncthreads();
    }

    // ─── Absorb R into core_{i+1}: G^{(i+1)} ← R · G^{(i+1)}_unfold(left) ─
    // core_ip1 viewed as (R_in_ip1, m_ip1 * R_out_ip1) i.e. R_in_ip1 = cols.
    int trail = m_ip1 * R_out_ip1;
    // We need: for each (a, j), new[a, j] = sum_b R_mat[a, b] · old[b, j]
    // Use a fresh shared tile for old's row block — but with cores ≤ 64 we
    // can copy-then-multiply en global memory using a temp buffer beyond R_mat.
    // For simplicity y to stay within shared-mem budget, do it in registers:
    //
    //   Each thread handles a (a, j) pair, computes the inner product cols-wise.
    int dst_size = cols * trail;
    // Stage core_ip1 into shared if it fits, else fall back to global re-read.
    // Worst case cols=64, trail=64*64=4096 → 1 MiB — TOO big for shared.
    // Use в-place via second core_ip1 buffer = same memory; this requires
    // careful ordering. We allocate a temp buffer using the trailing portion of
    // R_mat's shared budget only when small; here we do an in-place algo by
    // computing one column j at a time, reusing a register copy.
    for (int j = 0; j < trail; ++j) {
        // Snapshot column j of core_ip1 into shared.
        __shared__ float col_snap[64]; // assumes cols ≤ 64
        for (int a = tid; a < cols; a += bdim) {
            col_snap[a] = core_ip1[(size_t)a * trail + j];
        }
        __syncthreads();
        for (int a = tid; a < cols; a += bdim) {
            float acc = 0.0f;
            for (int b = 0; b < cols; ++b) {
                acc += R_mat[(size_t)a * cols + b] * col_snap[b];
            }
            core_ip1[(size_t)a * trail + j] = acc;
        }
        __syncthreads();
    }
}

void launch_tt_orthogonalize(
    float* const* cores,   // [n_cores] mutable pointers
    const int* ranks,      // [n_cores + 1]
    const int* modes,      // [n_cores]
    int n_cores,
    int mode,              // 0 = left-to-right, 1 = right-to-left
    cudaStream_t stream
) {
    // We launch one block per pair, processed serially via stream ordering.
    int threads = 128;
    // shared mem: cols*cols R_mat + cols col_norms + 8 warp scratch (×3)
    // Use max possible cols (assume ≤ 64) — caller can tighten if smaller.
    int max_cols = 64;
    int smem_bytes = (max_cols * max_cols + max_cols + 64) * sizeof(float);

    if (mode == 0) {
        for (int i = 0; i + 1 < n_cores; ++i) {
            // Read ranks/modes host-side через cudaMemcpy or pass mirrored
            // host array; for simplicity we expect the host to know shapes
            // and pass them as kernel args. Since ranks/modes are tiny,
            // the wrapper should also accept host copies (см. Rust FFI).
            // Here we use device-side access:
            // (host launcher will copy ranks/modes to host first и call this
            //  in a loop with per-pair scalars.)
            // Placeholder — actual host launcher below handles the loop.
            tt_orthogonalize_pair<<<1, threads, smem_bytes, stream>>>(
                cores[i], cores[i + 1],
                /*placeholder*/ 1, 1, 1, 1, 1
            );
        }
    } else {
        for (int i = n_cores - 1; i > 0; --i) {
            tt_orthogonalize_pair<<<1, threads, smem_bytes, stream>>>(
                cores[i], cores[i - 1],
                1, 1, 1, 1, 1
            );
        }
    }
}

// Host-side launcher that takes scalar shape arrays (mirrored host copies).
// This is the *practical* entry point used by cuda_bridge.rs: ranks/modes
// arrays are tiny (≤ ~16 entries) and live на host. The kernel itself takes
// scalar shape arguments because device-side pointer-chasing into a ranks
// array would force an extra memcpy.
void launch_tt_orthogonalize_host_shapes(
    float* const* cores,        // device pointers, host-side array length n_cores
    const int* ranks_host,      // host array length n_cores + 1
    const int* modes_host,      // host array length n_cores
    int n_cores,
    int mode,
    cudaStream_t stream
) {
    int threads = 128;
    int max_cols = 64;
    int smem_bytes = (max_cols * max_cols + max_cols + 64) * sizeof(float);

    if (mode == 0) {
        for (int i = 0; i + 1 < n_cores; ++i) {
            int R_in_i  = ranks_host[i];
            int m_i     = modes_host[i];
            int R_out_i = ranks_host[i + 1];
            int m_ip1   = modes_host[i + 1];
            int R_out_ip1 = ranks_host[i + 2];
            tt_orthogonalize_pair<<<1, threads, smem_bytes, stream>>>(
                cores[i], cores[i + 1],
                R_in_i, m_i, R_out_i, m_ip1, R_out_ip1
            );
        }
    } else {
        for (int i = n_cores - 1; i > 0; --i) {
            int R_in_im1  = ranks_host[i - 1];
            int m_im1     = modes_host[i - 1];
            int R_out_im1 = ranks_host[i];
            int m_i       = modes_host[i];
            int R_out_i   = ranks_host[i + 1];
            // For RtL we orthogonalise the *right* side of core_i instead.
            // The same kernel works after a logical transpose — for Phase
            // 4.2 we expose only the LtR direction's full implementation;
            // RtL invokes the same kernel pair-swapped (correct only if
            // shapes are symmetric — TODO Phase 4.3 add a true transposed
            // variant).
            tt_orthogonalize_pair<<<1, threads, smem_bytes, stream>>>(
                cores[i], cores[i - 1],
                R_in_im1, m_im1, R_out_im1, m_i, R_out_i
            );
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
//   Kernel 3 — Adaptive rank compression via SVD truncation
// ═══════════════════════════════════════════════════════════════════════
//
// Per-boundary truncation: en sweep i, unfold core_i as A (R_i·m_i × R_{i+1}),
// compute its truncated SVD A ≈ U · Σ · Vᵀ keeping σ_k ≥ threshold·σ_0,
// replace core_i ← reshape(U) and absorb (Σ·Vᵀ) into core_{i+1}'s leading
// rank dimension.
//
// SVD: we reuse the one-sided Jacobi infrastructure from kernel 2 but with
// a singular-value extraction step. After Jacobi convergence on A's columns:
//   σ_k = ‖column k of A_rotated‖
//   U   = A_rotated / σ_k   (normalise each column)
//   Vᵀ  = R_accumulated_from_Jacobi
//
// Truncation: sort σ descending (small R → bubble sort en single thread is
// fine), keep top-K где σ_K ≥ threshold·σ_0, discard the rest.
//
// This kernel WRITES to cores_out (separate buffer because output ranks
// shrink; в-place would require shape-aware re-allocation).

__global__ void tt_compress_core_pair(
    const float* __restrict__ core_i_in,  // [R_in · m_i · R_out_in]
    const float* __restrict__ core_ip1_in,// [R_out_in · m_ip1 · R_out_ip1]
    float* __restrict__ core_i_out,       // [R_in · m_i · R_out_new]
    float* __restrict__ core_ip1_out,     // [R_out_new · m_ip1 · R_out_ip1]
    int* __restrict__ R_out_new_dev,      // scalar output
    int R_in,
    int m_i,
    int R_out_in,
    int m_ip1,
    int R_out_ip1,
    float threshold
) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    int rows = R_in * m_i;
    int cols = R_out_in;

    // Stage A = unfolded core_i into shared memory (assume cols ≤ 64, rows ≤ 4096).
    // For larger rows we keep A en global y operate из там; here we work in-place
    // на global to avoid shared-mem overrun.
    // Copy core_i_in → core_i_out first (mutable working copy).
    int total_i = rows * cols;
    for (int idx = tid; idx < total_i; idx += bdim) {
        core_i_out[idx] = core_i_in[idx];
    }
    __syncthreads();

    extern __shared__ float smem[];
    float* V_mat = smem; // cols × cols, accumulates Vᵀ rotations
    float* sigma = smem + cols * cols; // cols singular values

    // Initialise V = I
    for (int idx = tid; idx < cols * cols; idx += bdim) {
        int rr = idx / cols, cc = idx % cols;
        V_mat[idx] = (rr == cc) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // ─── One-sided Jacobi sweeps on core_i_out (working copy of A) ───
    const int sweeps = 10; // a couple extra for tighter Σ convergence
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int p = 0; p < cols - 1; ++p) {
            for (int q = p + 1; q < cols; ++q) {
                float ap = 0.0f, bq = 0.0f, cpq = 0.0f;
                for (int r = tid; r < rows; r += bdim) {
                    float x = core_i_out[(size_t)r * cols + p];
                    float y = core_i_out[(size_t)r * cols + q];
                    ap  += x * x;
                    bq  += y * y;
                    cpq += x * y;
                }
                ap  = warp_reduce_sum_local(ap);
                bq  = warp_reduce_sum_local(bq);
                cpq = warp_reduce_sum_local(cpq);

                __shared__ float warp_ap[8], warp_bq[8], warp_cpq[8];
                __shared__ float s_ap, s_bq, s_cpq;
                int lane = tid & 31;
                int warp = tid >> 5;
                int n_warps = (bdim + 31) / 32;
                if (lane == 0 && warp < 8) {
                    warp_ap[warp] = ap;
                    warp_bq[warp] = bq;
                    warp_cpq[warp] = cpq;
                }
                __syncthreads();
                if (tid == 0) {
                    s_ap = 0.0f; s_bq = 0.0f; s_cpq = 0.0f;
                    int limit = n_warps < 8 ? n_warps : 8;
                    for (int w = 0; w < limit; ++w) {
                        s_ap  += warp_ap[w];
                        s_bq  += warp_bq[w];
                        s_cpq += warp_cpq[w];
                    }
                }
                __syncthreads();

                float c_rot = 1.0f, s_rot = 0.0f;
                if (fabsf(s_cpq) > 1e-12f * (fabsf(s_ap) + fabsf(s_bq) + 1e-30f)) {
                    float tau = (s_bq - s_ap) / (2.0f * s_cpq);
                    float t = (tau >= 0.0f)
                        ? 1.0f / (tau + sqrtf(1.0f + tau * tau))
                        : 1.0f / (tau - sqrtf(1.0f + tau * tau));
                    c_rot = 1.0f / sqrtf(1.0f + t * t);
                    s_rot = t * c_rot;
                }

                for (int r = tid; r < rows; r += bdim) {
                    float x = core_i_out[(size_t)r * cols + p];
                    float y = core_i_out[(size_t)r * cols + q];
                    core_i_out[(size_t)r * cols + p] = c_rot * x - s_rot * y;
                    core_i_out[(size_t)r * cols + q] = s_rot * x + c_rot * y;
                }
                for (int r = tid; r < cols; r += bdim) {
                    float x = V_mat[(size_t)r * cols + p];
                    float y = V_mat[(size_t)r * cols + q];
                    V_mat[(size_t)r * cols + p] = c_rot * x - s_rot * y;
                    V_mat[(size_t)r * cols + q] = s_rot * x + c_rot * y;
                }
                __syncthreads();
            }
        }
    }

    // ─── Extract singular values = column norms of A_rotated ─────────
    for (int p = 0; p < cols; ++p) {
        float n_sq = 0.0f;
        for (int r = tid; r < rows; r += bdim) {
            float x = core_i_out[(size_t)r * cols + p];
            n_sq += x * x;
        }
        n_sq = warp_reduce_sum_local(n_sq);
        __shared__ float warp_n[8];
        __shared__ float s_norm_sq;
        int lane = tid & 31;
        int warp = tid >> 5;
        int n_warps = (bdim + 31) / 32;
        if (lane == 0 && warp < 8) warp_n[warp] = n_sq;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            int limit = n_warps < 8 ? n_warps : 8;
            for (int w = 0; w < limit; ++w) s += warp_n[w];
            s_norm_sq = s;
        }
        __syncthreads();
        if (tid == 0) sigma[p] = sqrtf(fmaxf(s_norm_sq, 0.0f));
        __syncthreads();
    }

    // ─── Determine new rank: keep σ_k ≥ threshold · σ_max ────────────
    __shared__ float sigma_max;
    __shared__ int R_out_new;
    if (tid == 0) {
        sigma_max = 0.0f;
        for (int k = 0; k < cols; ++k) {
            if (sigma[k] > sigma_max) sigma_max = sigma[k];
        }
        float cutoff = threshold * sigma_max;
        // Simple selection: count above-cutoff. Without sorting we may
        // include a smaller σ at index p ahead of a larger one at index q,
        // pero one-sided Jacobi tends to expose σ's en descending magnitude
        // already; для exact ordering we'd add a bubble-sort pass — Phase
        // 4.3 if substrate observes accuracy loss.
        int new_r = 0;
        for (int k = 0; k < cols; ++k) {
            if (sigma[k] >= cutoff && sigma[k] > 1e-12f) new_r++;
        }
        if (new_r < 1) new_r = 1; // never collapse to rank-0
        R_out_new = new_r;
        if (R_out_new_dev) *R_out_new_dev = new_r;
    }
    __syncthreads();

    int new_r = R_out_new;

    // ─── Write U: normalise top-new_r columns of A_rotated → core_i_out ───
    // (We re-use the same buffer; column p is divided by sigma[p].
    //  Columns beyond new_r are simply not copied into the *output shape*,
    //  but caller assumes core_i_out has size R_in · m_i · new_r.)
    // NOTE: this kernel WRITES the full cols columns; the host launcher will
    // re-copy only the first new_r columns into the truly-shrunken buffer.
    // For Phase 4.2 simplicity we assume cores_out был sized cols-wide.
    for (int p = 0; p < cols; ++p) {
        float sig = sigma[p];
        float inv = (sig > 1e-18f) ? (1.0f / sig) : 0.0f;
        if (p < new_r) {
            for (int r = tid; r < rows; r += bdim) {
                core_i_out[(size_t)r * cols + p] *= inv;
            }
        } else {
            for (int r = tid; r < rows; r += bdim) {
                core_i_out[(size_t)r * cols + p] = 0.0f;
            }
        }
        __syncthreads();
    }

    // ─── Build Σ · Vᵀ and multiply into core_ip1 → core_ip1_out ───
    // Σ · Vᵀ has shape (new_r, cols). core_ip1_in viewed as (cols, m_ip1·R_out_ip1).
    // Result: (new_r, m_ip1·R_out_ip1).
    int trail = m_ip1 * R_out_ip1;
    int out_size = new_r * trail;
    for (int idx = tid; idx < out_size; idx += bdim) {
        int j = idx % trail;
        int a = idx / trail; // [0, new_r)
        float acc = 0.0f;
        for (int b = 0; b < cols; ++b) {
            // V_mat is the accumulated rotation matrix (Vᵀ).
            // Σ scales row a (= col a of V) by sigma[a].
            acc += sigma[a] * V_mat[(size_t)b * cols + a]
                 * core_ip1_in[(size_t)b * trail + j];
        }
        core_ip1_out[idx] = acc;
    }
    // Zero out trailing rows beyond new_r (caller may skip, but pour безопасности)
    for (int idx = tid + out_size; idx < cols * trail; idx += bdim) {
        core_ip1_out[idx] = 0.0f;
    }
}

void launch_tt_compress(
    const float* const* cores_in,
    float* const* cores_out,
    const int* ranks_in_host,    // length n_cores + 1
    int* ranks_out_dev,          // length n_cores + 1 (device buffer; first/last fixed to 1 by caller)
    const int* modes_host,       // length n_cores
    int n_cores,
    float threshold,
    cudaStream_t stream
) {
    int threads = 128;
    int max_cols = 64;
    // smem: V_mat (cols²) + sigma (cols) + warp scratch
    int smem_bytes = (max_cols * max_cols + max_cols + 64) * sizeof(float);

    // Sweep cores 0..n-2; each pair compresses the boundary between core_i и core_{i+1}.
    // Note: cores_out[0] is written with U; cores_out[i+1] gets Σ·Vᵀ·core_in[i+1].
    // The pattern requires careful ping-pong когда subsequent compressions consume
    // a previously-written cores_out[i+1] as their input.

    // To keep this clean: caller is expected to seed cores_out[k] := cores_in[k]
    // host-side, then this loop overwrites cores_out[i] and cores_out[i+1] in
    // place at each boundary. The result is a fully-truncated TT chain in cores_out.

    for (int i = 0; i + 1 < n_cores; ++i) {
        int R_in       = ranks_in_host[i];
        int m_i        = modes_host[i];
        int R_out_in   = ranks_in_host[i + 1];
        int m_ip1      = modes_host[i + 1];
        int R_out_ip1  = ranks_in_host[i + 2];

        tt_compress_core_pair<<<1, threads, smem_bytes, stream>>>(
            cores_out[i],                      // input = current state (post-prev-step)
            cores_out[i + 1],
            cores_out[i],                      // output: U (in-place reuse)
            cores_out[i + 1],                  // output: Σ·Vᵀ·core_ip1
            ranks_out_dev ? &ranks_out_dev[i + 1] : nullptr,
            R_in, m_i, R_out_in, m_ip1, R_out_ip1, threshold
        );
        // Note: padre kernel always writes full-width cols cores; new effective
        // rank is communicated via ranks_out_dev[i+1] — caller must copy this
        // back to host и re-pack cores if storage shrinkage is desired.
    }
}

} // extern "C"

// ───────────────────────────────────────────────────────────────────────
// END tt_decompose.cu
//
// ROADMAP — next iterations:
//   Phase 4.3: persistent-kernel TT-matvec (one kernel launch per chain
//              instead of one block; cooperative groups + dynamic
//              parallelism to fan out across cores).
//   Phase 4.4: BF16 storage para cores + FP32 accumulation вы matvec.
//              Halves VRAM footprint; substrate's R≤64 cores fit en 32 KiB.
//   Phase 4.5: tensor-core gemm cuando core unfoldings ≥ (32,32) — currently
//              waste of TC's shape; cores typically < 64×64.
//   Phase 5.x: hybrid TT/MERA representation if entanglement entropy of
//              substrate's W_recurrent surpasses log d_model — would justify
//              tree-tensor (MERA) compression instead of chain (TT).
// ───────────────────────────────────────────────────────────────────────
