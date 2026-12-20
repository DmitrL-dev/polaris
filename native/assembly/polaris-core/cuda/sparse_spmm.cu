// sparse_spmm.cu — GPU kernels for substrate's CSR sparse attention path.
//
// Sprint #257 Omega Transition Phase 4.3
//
// Substrate's `sparse_attention.rs` currently builds and applies CSR masks on
// CPU. At d_model=4506 with k_ratio=0.1:
//   - mask build cost  ≈ O(d² log d) ≈ 4506² × ~12 ≈ 244M ops on one thread
//   - mask apply cost  ≈ O(nnz)      ≈ 4506 × 450 ≈ 2M MAC, but cache-unfriendly
//   - matvec via mask  ≈ O(nnz)      same scale, on single core
//
// These kernels move the entire pipeline to RTX 4060 Ada (sm_89):
//
//   launch_sparse_topk_mask_build  — per-row bitonic top-K selection in SMEM
//   launch_sparse_spmv             — CSR matrix × dense vector (warp-coop dot)
//   launch_sparse_spmm             — CSR matrix × dense matrix (2-D tile grid)
//   launch_sparse_apply_mask       — gather: emit only mask-active entries
//
// Design choices:
//   - One block per row. d=4506 rows → 4506 blocks, all SMs (24 on Ada) saturated.
//   - Warp-cooperative reductions (forward-declared local helpers — see below)
//     to avoid symbol collision с `polaris_kernels.cu::warp_reduce_*`.
//   - Top-K via bitonic-style insertion into a fixed-size SMEM heap. For
//     k ≤ 32 a single warp owns the heap; for k ≤ 256 the block coordinates
//     с lane-wise compare-and-swap stages.
//   - Output CSR is "sorted CSR": column indices ascending per row. Substrate's
//     CPU matvec relies on monotonic access for cache prefetch; we preserve that
//     contract so a hot swap CPU↔GPU never changes semantics.
//   - row_offsets dtype = int32. nnz_max = d * k ≈ 4506 × 451 ≈ 2.0M < 2³¹.
//     Switch к int64 only if d × k > INT_MAX (won't happen на Ada 8GB).
//   - Pure CUDA C++; no cuSPARSE dependency (minimum-deps mandate from Phase 4.1).
//   - FP32 accumulation throughout. BF16 storage variant deferred to Phase 5.3
//     (will need separate launchers, не parametrized here — мы держим один
//     numeric path до validation completes).

#include <cuda_runtime.h>
#include <cstdint>
#include <cfloat>

// ─── Forward-declared local warp reductions ──────────────────────────────
//
// `polaris_kernels.cu` and `conscience_projector.cu` already define
// `warp_reduce_sum` / `warp_reduce_sum_local`. Each .cu compiles в its own
// TU but nvcc/ptxas can merge __device__ symbols at link — we use the
// *_local suffix к stay в the same convention as Phase 4.1.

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

// Argmax over a warp: returns (max_value, max_index) at lane 0.
// Used inside the top-K loop when k <= 32.
__device__ __forceinline__ void warp_reduce_argmax_local(
    float& val, int& idx
) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        float other_v = __shfl_down_sync(0xFFFFFFFF, val, offset);
        int   other_i = __shfl_down_sync(0xFFFFFFFF, idx, offset);
        if (other_v > val) {
            val = other_v;
            idx = other_i;
        }
    }
}

extern "C" {

// ═══════════════════════════════════════════════════════════════════════
//  Kernel 1 — Top-K Mask Build
// ═══════════════════════════════════════════════════════════════════════
//
// Builds CSR (row_offsets, col_indices, values) from a dense weights[d × d].
// For each row r we keep the K largest |weights[r, j]| и emit them sorted
// by column ascending (so it's "canonical sorted CSR" — matches CPU path).
//
// Strategy: k-pass argmax with masking.
//
//   1. Each thread streams its stride of the row, tracking its local
//      maximum (value, column index).
//   2. Block-wide warp_reduce_argmax_local collapses to one (max_v, max_c).
//   3. Lane 0 writes (max_v, max_c) к winners[t] (t = current top-K slot).
//   4. Mark `taken[max_c] = 1` in SMEM so the next pass skips it.
//   5. Repeat для K iterations.
//
// Complexity: O(K · d / threads_per_block). For K=451 (k_ratio=0.1) and
// d=4506 с 256 threads, that's 451 × 18 ≈ 8100 FMAs per block, all on chip.
// Beats CPU sort's O(d log d) ≈ 54000 ops per row, и parallel across d rows.
//
// Better algorithms exist (radix-K, bitonic merge) but this argmax loop
// is simple, deterministic, и numerically stable — properties substrate's
// POPPER hypothesis testing values over raw throughput.
//
// SMEM layout (per block):
//   taken[d_cols]        : 1 byte per column, dynamic (allocated by launcher)
//   winners_v[k]         : float, top-K values in selection order
//   winners_c[k]         : int,   top-K column indices in selection order
//
// After the K passes we run a small odd-even sort on (winners_c, winners_v)
// в SMEM к produce ascending-column output. K ≤ ~512 in practice, so an
// O(K²) sort на a single warp is fine (~8k swaps for K=128, < 5 µs).

__global__ void sparse_topk_mask_build_kernel(
    const float* __restrict__ weights,   // [d × d_cols] row-major
    int*         __restrict__ row_offsets, // [d_rows + 1]
    int*         __restrict__ col_indices, // [d_rows * k]
    float*       __restrict__ values,      // [d_rows * k]
    int d_rows,
    int d_cols,
    int k
) {
    int row = blockIdx.x;
    if (row >= d_rows) return;
    int tid = threadIdx.x;

    extern __shared__ unsigned char smem_raw[];
    // taken[] : d_cols bytes
    unsigned char* taken = smem_raw;
    // winners[]: aligned at d_cols rounded up to 4
    int   off = ((d_cols + 3) / 4) * 4;
    float* winners_v = reinterpret_cast<float*>(smem_raw + off);
    int*   winners_c = reinterpret_cast<int*>(smem_raw + off + k * sizeof(float));

    // Init `taken` к zero in parallel.
    for (int j = tid; j < d_cols; j += blockDim.x) {
        taken[j] = 0;
    }
    __syncthreads();

    const float* w_row = weights + (size_t)row * d_cols;

    // ─── K passes of argmax-with-mask ──────────────────────────────────
    for (int t = 0; t < k; t++) {
        float local_v = -FLT_MAX;
        int   local_c = -1;

        for (int j = tid; j < d_cols; j += blockDim.x) {
            if (taken[j]) continue;
            float v = fabsf(w_row[j]);
            if (v > local_v) {
                local_v = v;
                local_c = j;
            }
        }

        // Warp-level argmax (only lane 0 of each warp holds the winner).
        warp_reduce_argmax_local(local_v, local_c);

        // Stage warp winners в shared, then have warp 0 reduce them.
        int lane = tid & 31;
        int warp = tid >> 5;
        int num_warps = (blockDim.x + 31) / 32;

        // Reuse the tail of `taken` (past d_cols) as warp-staging area —
        // не overlap because we already advanced `off` past it.
        // Stage on dedicated SMEM via reinterpret of a small scratch.
        // To stay simple, we use winners_v/winners_c slots [k..k+num_warps)
        // as scratch. The launcher allocates k+32 slots для this margin.
        if (lane == 0) {
            winners_v[k + warp] = local_v;
            winners_c[k + warp] = local_c;
        }
        __syncthreads();

        float global_v = -FLT_MAX;
        int   global_c = -1;
        if (warp == 0) {
            if (tid < num_warps) {
                global_v = winners_v[k + tid];
                global_c = winners_c[k + tid];
            }
            warp_reduce_argmax_local(global_v, global_c);
            if (tid == 0) {
                winners_v[t] = global_v;
                winners_c[t] = global_c;
                if (global_c >= 0) {
                    taken[global_c] = 1;
                }
            }
        }
        __syncthreads();
    }

    // ─── Sort winners by column ascending ──────────────────────────────
    // Odd-even transposition sort. K ≤ 512 keeps this cheap.
    // Single warp does it к avoid extra sync points.
    if (tid < 32) {
        for (int phase = 0; phase < k; phase++) {
            int start = (phase & 1);
            for (int i = start + tid; i + 1 < k; i += 2 * 32) {
                int   c0 = winners_c[i];
                int   c1 = winners_c[i + 1];
                if (c0 > c1) {
                    winners_c[i]     = c1;
                    winners_c[i + 1] = c0;
                    float v0 = winners_v[i];
                    float v1 = winners_v[i + 1];
                    winners_v[i]     = v1;
                    winners_v[i + 1] = v0;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // ─── Emit to global CSR arrays ─────────────────────────────────────
    int base = row * k;
    for (int t = tid; t < k; t += blockDim.x) {
        int c = winners_c[t];
        col_indices[base + t] = c;
        // Re-fetch *signed* weight at this column (winner table held |w|).
        values[base + t] = (c >= 0) ? w_row[c] : 0.0f;
    }

    // ─── Write row_offsets (one thread, regular stride). ───────────────
    // Caller's launcher fills row_offsets[0..d_rows+1] = {0, k, 2k, ..., d*k}
    // by convention since K is uniform per row. We still write here
    // defensively in case launcher omits initialization.
    if (tid == 0) {
        row_offsets[row] = row * k;
        if (row == d_rows - 1) {
            row_offsets[d_rows] = d_rows * k;
        }
    }
}

void launch_sparse_topk_mask_build(
    const float* weights,
    int*   row_offsets,
    int*   col_indices,
    float* values,
    int    d_rows,
    int    d_cols,
    int    k,
    cudaStream_t stream
) {
    // Choose threads so we have ≥ 1 warp но ≤ K candidates в the final reduce.
    int threads = 256;
    if (k < 32) threads = 64;
    int num_warps = (threads + 31) / 32;
    int blocks = d_rows;

    // SMEM: taken (d_cols bytes, padded to multiple of 4) +
    //       winners_v (k + num_warps floats) +
    //       winners_c (k + num_warps ints)
    int padded_taken = ((d_cols + 3) / 4) * 4;
    size_t smem_bytes = padded_taken
                      + (k + num_warps) * sizeof(float)
                      + (k + num_warps) * sizeof(int);

    sparse_topk_mask_build_kernel<<<blocks, threads, smem_bytes, stream>>>(
        weights, row_offsets, col_indices, values, d_rows, d_cols, k
    );
}

// ═══════════════════════════════════════════════════════════════════════
//  Kernel 2 — Sparse Mat × Dense Vec  (CSR SpMV)
// ═══════════════════════════════════════════════════════════════════════
//
// y[i] = Σ_{k ∈ row i} values[k] * x[col_indices[k]]
//
// One block per row; warps cooperate on the per-row dot product.
// For substrate's typical nnz_per_row = 451 (k_ratio=0.1, d=4506):
//   - 14 segments of 32 nnz fit в a warp's worth of work.
//   - 256-thread block reads nnz/256 ≈ 2 entries per thread, 1 warp-reduce.

__global__ void sparse_spmv_kernel(
    const int*   __restrict__ row_offsets,
    const int*   __restrict__ col_indices,
    const float* __restrict__ values,
    const float* __restrict__ x,
    float*       __restrict__ y,
    int d_rows
) {
    int row = blockIdx.x;
    if (row >= d_rows) return;
    int tid = threadIdx.x;

    int row_start = row_offsets[row];
    int row_end   = row_offsets[row + 1];
    int nnz       = row_end - row_start;

    float acc = 0.0f;
    for (int p = tid; p < nnz; p += blockDim.x) {
        int   c = col_indices[row_start + p];
        float v = values[row_start + p];
        acc += v * x[c];
    }

    // Warp reduce then block reduce.
    acc = warp_reduce_sum_local(acc);

    extern __shared__ float sdata[];
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = (blockDim.x + 31) / 32;
    if (lane == 0) sdata[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float total = (tid < num_warps) ? sdata[tid] : 0.0f;
        total = warp_reduce_sum_local(total);
        if (tid == 0) {
            y[row] = total;
        }
    }
}

void launch_sparse_spmv(
    const int*   row_offsets,
    const int*   col_indices,
    const float* values,
    const float* x,
    float*       y,
    int          d_rows,
    cudaStream_t stream
) {
    int threads = 128;
    int blocks  = d_rows;
    int num_warps = (threads + 31) / 32;
    size_t smem_bytes = num_warps * sizeof(float);
    sparse_spmv_kernel<<<blocks, threads, smem_bytes, stream>>>(
        row_offsets, col_indices, values, x, y, d_rows
    );
}

// ═══════════════════════════════════════════════════════════════════════
//  Kernel 3 — Sparse Mat × Dense Mat  (CSR SpMM)
// ═══════════════════════════════════════════════════════════════════════
//
// C[i, j] = Σ_{k ∈ row i of A} A.values[k] * B[A.col_indices[k], j]
//
// 2-D grid: blockIdx.x = row of A, blockIdx.y = column-tile of B.
// Each block holds one row's nnz в registers (re-fetched from gmem),
// и computes a tile of C[row, j_start..j_start+TILE) columns concurrently.
//
// TILE = 32 (= warpSize): one warp owns one tile. Threads inside the warp
// each compute one column of the output tile, sharing the nnz stream.
//
// Layout assumption: B is row-major [d × k_b]; C row-major [d × k_b].
// d_rows = A.rows = A.cols = d  (substrate's W matrices are square).

#define SPMM_TILE 32

__global__ void sparse_spmm_kernel(
    const int*   __restrict__ row_offsets,
    const int*   __restrict__ col_indices,
    const float* __restrict__ values,
    const float* __restrict__ B,          // [d_rows × k_b] row-major
    float*       __restrict__ C,          // [d_rows × k_b] row-major
    int d_rows,
    int k_b
) {
    int row     = blockIdx.x;
    int j_tile  = blockIdx.y * SPMM_TILE;
    if (row >= d_rows) return;
    if (j_tile >= k_b)  return;

    int tid = threadIdx.x; // 0..SPMM_TILE-1
    int j   = j_tile + tid;
    bool live = (j < k_b);

    int row_start = row_offsets[row];
    int row_end   = row_offsets[row + 1];

    float acc = 0.0f;
    // Stream nnz; every thread evaluates the same nnz against its own
    // output column j. col_indices/values reads are warp-coalesced (broadcast
    // through L1 since all 32 threads read the same address).
    for (int p = row_start; p < row_end; p++) {
        int   c = col_indices[p];
        float v = values[p];
        if (live) {
            acc += v * B[(size_t)c * k_b + j];
        }
    }
    if (live) {
        C[(size_t)row * k_b + j] = acc;
    }
}

void launch_sparse_spmm(
    const int*   row_offsets,
    const int*   col_indices,
    const float* values,
    const float* B,
    float*       C,
    int          d_rows,
    int          k_b,
    cudaStream_t stream
) {
    dim3 block(SPMM_TILE, 1, 1);
    dim3 grid(d_rows, (k_b + SPMM_TILE - 1) / SPMM_TILE, 1);
    sparse_spmm_kernel<<<grid, block, 0, stream>>>(
        row_offsets, col_indices, values, B, C, d_rows, k_b
    );
}

// ═══════════════════════════════════════════════════════════════════════
//  Kernel 4 — Apply Mask (Gather)
// ═══════════════════════════════════════════════════════════════════════
//
// Given a dense activation `dense_input[d × d]` и a CSR mask
// (row_offsets, col_indices), produce `output[d × d]` where
//   output[r, c] = dense_input[r, c]  if (r, c) is в mask
//                = 0                  otherwise
//
// Two-pass implementation:
//   Pass A (memset): set output[0..d*d] = 0 via a coarse kernel.
//                    (We could fold it but masked rows still need cleared
//                    entries; cudaMemsetAsync from the launcher avoids a
//                    separate kernel, see below.)
//   Pass B (gather): one warp per row writes only the active columns.
//
// We do the memset on the launcher side (cudaMemsetAsync) — single API
// call, zero kernel launch overhead, и it's the canonical pattern. The
// gather kernel writes only nnz entries afterward.

__global__ void sparse_apply_mask_kernel(
    const float* __restrict__ dense_input,  // [d × d] row-major
    const int*   __restrict__ row_offsets,
    const int*   __restrict__ col_indices,
    float*       __restrict__ output,       // [d × d] row-major, pre-zeroed
    int d_rows,
    int d_cols
) {
    int row = blockIdx.x;
    if (row >= d_rows) return;
    int tid = threadIdx.x;

    int row_start = row_offsets[row];
    int row_end   = row_offsets[row + 1];
    int nnz       = row_end - row_start;

    const float* in_row = dense_input + (size_t)row * d_cols;
    float*       out_row = output      + (size_t)row * d_cols;

    for (int p = tid; p < nnz; p += blockDim.x) {
        int c = col_indices[row_start + p];
        // Defensive bounds — substrate's mask builder guarantees c в [0, d_cols),
        // но we accept tampered CSR gracefully.
        if (c >= 0 && c < d_cols) {
            out_row[c] = in_row[c];
        }
    }
}

void launch_sparse_apply_mask(
    const float* dense_input,
    const int*   row_offsets,
    const int*   col_indices,
    float*       output,
    int          d_rows,
    int          d_cols,
    cudaStream_t stream
) {
    // Pre-zero the output. cudaMemsetAsync touches every byte; for d=4506
    // that's 81 MB / ~150 GB/s = ~0.5ms. Fine for refresh-cadence calls.
    cudaMemsetAsync(
        output,
        0,
        (size_t)d_rows * d_cols * sizeof(float),
        stream
    );

    int threads = 128;
    int blocks  = d_rows;
    sparse_apply_mask_kernel<<<blocks, threads, 0, stream>>>(
        dense_input, row_offsets, col_indices, output, d_rows, d_cols
    );
}

} // extern "C"
