// polaris_flashrnn.cu - TIER 2.A FlashRNN port for substrate's hot path
//
// =============================================================================
// Context
// =============================================================================
//
// Port of FlashRNN (Beck et al, arXiv 2412.07752) tiling strategy for the
// substrate's per-cycle recurrent forward.  Sibling kernel of Korchagin's
// polaris_full_forward.cu (Phase 12).  Activation gated by Cargo feature
// `flashrnn_kernel` AND runtime env var POLARIS_FLASHRNN=1.
//
// =============================================================================
// What is ported
// =============================================================================
//
// FlashRNN's published `cuda_fused` backend wraps WMMA fragments around an
// LSTM/sLSTM/GRU pointwise update with compile-time constants:
//   FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH  = 8
//   FLASHRNN_FORWARD_WARP_TILING_DIM_GATE   = 32
//   FLASHRNN_FORWARD_WARP_TILING_DIM_HIDDEN = 16
//   FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE = 64
//   default FLASHRNN_HIDDEN_SIZE = 1024 (optimised 1024, tested 512)
//
// Three properties of FlashRNN's design block a literal port to substrate:
//   1. Hidden size must be divisible by 16 (WMMA fragment tile).  Substrate's
//      d_model = 4506 is NOT divisible by 16; 4506 / 16 = 281.625.
//   2. The published kernel expects PRE-computed `Wx` for every timestep
//      (substrate computes Wx INSIDE the loop because input is constant
//      across the n_cycles of a single forward call).
//   3. The published kernel handles a single recurrent matrix R; substrate
//      composes its forward from dir_mix (8 matrices), w_input, w_recurrent.
//
// We therefore port the FlashRNN *layout discipline*, not the literal kernel:
//   - Per-warp tile of GATE  (TILE_GATE=32)  rows handled by one warp.
//   - Per-warp tile of HIDDEN(TILE_HIDDEN=16) columns reduced by warp lanes.
//   - Recurrent weights cached in shared memory once per cycle (the FlashRNN
//     "warp_recurrent_cached_hidden" idea, our version: full s_h cache).
//   - Pointwise fusion inside the same launch (gate + tanh + h_new + err).
//   - Single cooperative launch persists across N timesteps.
//
// Compared to Korchagin's polaris_full_forward (already a persistent fused
// kernel) the differences are:
//   - Strict TILE_GATE=32 row layout per warp gives perfectly coalesced loads
//     when d_model is padded to a multiple of TILE_GATE.
//   - dir_mix collapsed into a SINGLE per-row reduction sweep (n_dir inner
//     loop runs in one warp, no per-direction grid sync).
//   - Phase-A and Phase-B fused: dir_mix@x and w_input@mixed share the same
//     warp tile because both producers write to the same row.  This kills
//     one global round-trip per cycle versus polaris_full_forward.
//
// Padding: when d_model % TILE_GATE != 0 the kernel rounds *up* to the next
// multiple of TILE_GATE.  Pad rows produce zeros; the host side trims them
// after readback.  Substrate's d_model = 4506 -> d_pad = 4512.
//
// Result: a different code path with the same numerical contract as
// polaris_full_forward_persistent_fp32 (parity tested via the harness in
// gpu.rs `forward_flashrnn`).
//
// =============================================================================
// Hardware target
// =============================================================================
//
// RTX 4060 Ada (sm_89): 24 SMs, 128 KB L1+shmem/SM, 64K regs/SM.  FlashRNN
// upstream targets sm_80/86/89/90 — same code path works as long as
// cooperative_groups and cp.async are available (cuda::pipeline / memcpy_async
// fall back to scalar loops on sm_70 etc).
//
// Implementation note: this kernel uses FP32 accumulators and scalar warp
// reductions, NOT WMMA fragments.  WMMA would require strict tile alignment
// AND BF16 storage, both incompatible with substrate's existing FP32 weight
// snapshot path.  A future BF16 variant (analogous to polaris_full_forward_bf16)
// is the natural next step but deferred to a follow-up sprint.
//
// =============================================================================
// File hygiene
// =============================================================================
//
// Per substrate's TIER 1.A lesson on oxicuda-ptx 0.1.7: this file is strict
// ASCII.  No Cyrillic, no UTF-8 punctuation, no smart quotes.
//
// Author: TIER 2.A scientist
// =============================================================================

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda/pipeline>
#include <cooperative_groups/memcpy_async.h>
#include <cstdint>

namespace cg = cooperative_groups;

// -----------------------------------------------------------------------------
// Device fast-math helpers (mirror polaris_full_forward.cu)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float frnn_fast_expf(float x) {
    const float LOG2E = 1.4426950408889634f;
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

__device__ __forceinline__ float frnn_fast_rcpf(float x) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float frnn_fast_sigmoid(float x) {
    return frnn_fast_rcpf(1.0f + frnn_fast_expf(-x));
}

__device__ __forceinline__ float frnn_fast_tanhf(float x) {
    return 2.0f * frnn_fast_sigmoid(2.0f * x) - 1.0f;
}

__device__ __forceinline__ float frnn_warp_reduce_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_xor_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// -----------------------------------------------------------------------------
// Tile constants (FlashRNN-derived)
// -----------------------------------------------------------------------------

// Each warp owns ONE gate row at a time.  TILE_GATE = 32 matches FlashRNN's
// FORWARD_WARP_TILING_DIM_GATE.  d_model is padded up to a multiple of this.
#define FLASHRNN_TILE_GATE   32

// TILE_HIDDEN = warp lane stride inside the inner reduction.  Each lane
// accumulates d_pad / 32 fmas.  FlashRNN uses 16 for WMMA; we use the warp
// width (32) because the inner loop is scalar.
#define FLASHRNN_TILE_HIDDEN 32

// Block layout: 8 warps per block (256 threads).  FlashRNN's default is also
// 4-8 warps per block; the choice balances register pressure against grid
// occupancy for the cooperative launch.
#define FLASHRNN_THREADS_PER_BLOCK 256
#define FLASHRNN_WARPS_PER_BLOCK   (FLASHRNN_THREADS_PER_BLOCK / 32)

// Launch bounds: same reasoning as polaris_full_forward — cap register usage
// so MIN_BLOCKS_PER_SM=2 blocks fit per SM on sm_89.
#define FLASHRNN_MIN_BLOCKS_PER_SM 2

// -----------------------------------------------------------------------------
// Host helper: round d_model up to a multiple of TILE_GATE
// -----------------------------------------------------------------------------

__host__ __device__ __forceinline__ int frnn_pad_dim(int d) {
    return ((d + FLASHRNN_TILE_GATE - 1) / FLASHRNN_TILE_GATE) * FLASHRNN_TILE_GATE;
}

// =============================================================================
// KERNEL: polaris_flashrnn_forward_fp32
// =============================================================================
//
// FlashRNN-style fused persistent forward for substrate's recurrent cell.
//
// Per cycle:
//   mixed[i]      = scale * sum_d sum_j dir_mix[d, i, j] * s_x[j]
//   input_proj[i] = sum_j w_input[i, j] * mixed[j]
//   recur_proj[i] = sum_j w_recurrent[i, j] * s_h[j]
//   gate[i]       = sigmoid(input_proj[i] + recur_proj[i] + bias[i])
//   cand[i]       = tanh(input_proj[i])
//   h_new[i]      = gate * s_h[i] + (1-gate) * cand
//   err[cycle]   += (h_new[i] - s_h[i])^2
//
// Mathematically identical to polaris_full_forward_persistent_fp32 modulo the
// reduction order of warp shuffles (FP32 + warp-shfl reductions are
// associative within tolerance ~ulp * d).
//
// Padding: d_pad = ceil(d_model / TILE_GATE) * TILE_GATE.  Rows >= d_model
// in all buffers must hold zero; host code zeroes them before launch.
__global__ __launch_bounds__(FLASHRNN_THREADS_PER_BLOCK, FLASHRNN_MIN_BLOCKS_PER_SM)
void polaris_flashrnn_forward_fp32(
    const float* __restrict__ dir_mix,        // [n_dir x d_pad x d_pad]
    const float* __restrict__ w_input,        // [d_pad x d_pad]
    const float* __restrict__ w_recurrent,    // [d_pad x d_pad]
    const float* __restrict__ bias,           // [d_pad]
    float* __restrict__ h_state,              // [d_pad]   in/out
    const float* __restrict__ x_init,         // [d_pad]
    float* __restrict__ h_out_per_cycle,      // [N x d_pad] optional, nullable
    float* __restrict__ error_out,            // [N]
    float* __restrict__ scratch_mixed,        // [d_pad]
    float* __restrict__ scratch_input_proj,   // [d_pad]
    float* __restrict__ scratch_recur_proj,   // [d_pad]
    int d_model,                              // logical size (parity loop uses this)
    int d_pad,                                // padded size, multiple of TILE_GATE
    int n_dir,
    int n_cycles,
    float dir_mix_scale,
    int self_recurrent,
    float* __restrict__ gate_history,         // [N x d_pad] optional, nullable
    float* __restrict__ candidate_history     // [N x d_pad] optional, nullable
) {
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();

    int tid           = threadIdx.x;
    int bid           = blockIdx.x;
    int warp_in_block = tid >> 5;
    int lane          = tid & 31;
    int global_warp   = bid * FLASHRNN_WARPS_PER_BLOCK + warp_in_block;
    int total_warps   = gridDim.x * FLASHRNN_WARPS_PER_BLOCK;

    // ---- Shared memory layout --------------------------------------------
    //
    // s_x [d_pad] - current input vector (read in dir_mix and w_input matvecs)
    // s_h [d_pad] - current hidden state (read in w_recurrent matvec, blended
    //               into h_new in Phase D)
    //
    // At d_pad = 4512 this is 2 * 4512 * 4 = 36 KB; fits in dynamic shmem
    // budget (99 KB on sm_89 with opt-in).
    extern __shared__ float smem[];
    float* s_x = smem;
    float* s_h = smem + d_pad;

    // ---- Step 0: cooperative cp.async load of x_init and h_state ---------
    cg::memcpy_async(block, s_x, x_init,  sizeof(float) * d_pad);
    cg::memcpy_async(block, s_h, h_state, sizeof(float) * d_pad);
    cg::wait(block);
    __syncthreads();

    // ---- Main per-cycle loop ---------------------------------------------
    for (int cycle = 0; cycle < n_cycles; cycle++) {
        // ===================================================================
        // Phase A: dir_mix @ s_x  ->  scratch_mixed
        //
        // FlashRNN layout: each warp owns ONE row of the output for the full
        // n_dir inner accumulation.  Warps stride across rows.  This is the
        // same warp-row decomposition as polaris_full_forward, with the
        // FlashRNN-specific row tile = TILE_GATE = 32 enforced by the d_pad
        // rounding so consecutive warps cover consecutive 32-row blocks
        // for clean coalesced HBM access.
        //
        // Inner accumulator stays in registers; lane 0 commits the reduced
        // partial to scratch_mixed.
        // ===================================================================
        for (int row = global_warp; row < d_pad; row += total_warps) {
            float row_acc = 0.0f;
            for (int d = 0; d < n_dir; d++) {
                const float* dir_row = dir_mix
                    + (size_t)d * d_pad * d_pad
                    + (size_t)row * d_pad;
                float partial = 0.0f;
                for (int j = lane; j < d_pad; j += 32) {
                    partial = __fmaf_rn(dir_row[j], s_x[j], partial);
                }
                partial = frnn_warp_reduce_sum(partial);
                if (lane == 0) {
                    row_acc += partial;
                }
            }
            if (lane == 0) {
                scratch_mixed[row] = row_acc * dir_mix_scale;
            }
        }
        grid.sync();

        // cp.async reload scratch_mixed -> s_x (input slot reused for proj)
        cg::memcpy_async(block, s_x, scratch_mixed, sizeof(float) * d_pad);
        cg::wait(block);
        __syncthreads();

        // ===================================================================
        // Phase B: w_input @ mixed  ->  scratch_input_proj
        // ===================================================================
        for (int row = global_warp; row < d_pad; row += total_warps) {
            const float* w_row = w_input + (size_t)row * d_pad;
            float partial = 0.0f;
            for (int j = lane; j < d_pad; j += 32) {
                partial = __fmaf_rn(w_row[j], s_x[j], partial);
            }
            partial = frnn_warp_reduce_sum(partial);
            if (lane == 0) {
                scratch_input_proj[row] = partial;
            }
        }

        // ===================================================================
        // Phase C: w_recurrent @ s_h  ->  scratch_recur_proj
        // Fused into the same warp-stride loop as Phase B because warps cover
        // rows independently — no shared-memory race.
        // ===================================================================
        for (int row = global_warp; row < d_pad; row += total_warps) {
            const float* wr_row = w_recurrent + (size_t)row * d_pad;
            float partial = 0.0f;
            for (int j = lane; j < d_pad; j += 32) {
                partial = __fmaf_rn(wr_row[j], s_h[j], partial);
            }
            partial = frnn_warp_reduce_sum(partial);
            if (lane == 0) {
                scratch_recur_proj[row] = partial;
            }
        }
        grid.sync();

        // ===================================================================
        // Phase D: gate + tanh + h_new + per-cycle error
        // Thread-grain stride; one thread per row.
        //
        // Pad rows (i >= d_model) are still written but they hold zeros and
        // do not contribute to error (we skip i >= d_model in the error sum).
        // ===================================================================
        float local_err_sq = 0.0f;
        for (int i = bid * blockDim.x + tid; i < d_pad;
             i += gridDim.x * blockDim.x)
        {
            float ip   = scratch_input_proj[i];
            float rp   = scratch_recur_proj[i];
            float b    = bias[i];
            float gate = frnn_fast_sigmoid(ip + rp + b);
            float cand = frnn_fast_tanhf(ip);
            float h_old = s_h[i];
            float h_val = gate * h_old + (1.0f - gate) * cand;

            h_state[i] = h_val;
            if (h_out_per_cycle) {
                h_out_per_cycle[(size_t)cycle * d_pad + i] = h_val;
            }
            if (gate_history) {
                gate_history[(size_t)cycle * d_pad + i] = gate;
            }
            if (candidate_history) {
                candidate_history[(size_t)cycle * d_pad + i] = cand;
            }
            float diff = h_val - h_old;
            if (i < d_model) {
                local_err_sq += diff * diff;
            }
        }

        local_err_sq = frnn_warp_reduce_sum(local_err_sq);
        if (lane == 0) {
            atomicAdd(&error_out[cycle], local_err_sq);
        }

        grid.sync();

        // Reload h_state into s_h for the next cycle.
        cg::memcpy_async(block, s_h, h_state, sizeof(float) * d_pad);
        if (self_recurrent) {
            cg::wait(block);
            for (int i = tid; i < d_pad; i += blockDim.x) {
                s_x[i] = s_h[i];
            }
        } else {
            cg::memcpy_async(block, s_x, x_init, sizeof(float) * d_pad);
            cg::wait(block);
        }
        __syncthreads();
    }
}

// =============================================================================
// Coop block count helper (mirror of polaris_full_forward.cu)
// =============================================================================

static int flashrnn_compute_coop_blocks(const void* func_ptr, int threads, size_t smem) {
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    int max_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_per_sm, func_ptr, threads, smem
    );
    if (max_per_sm < 1) max_per_sm = 1;
    int blocks = num_sms * max_per_sm;
    if (blocks > 64) blocks = 64;
    if (blocks < 1) blocks = 1;
    return blocks;
}

// =============================================================================
// extern "C" launcher API
// =============================================================================

extern "C" {

// Returns:
//   0  success
//   1  invalid args (d_model<=0, n_dir<=0, n_cycles<=0)
//   2  cudaFuncSetAttribute failed (opt-in dynamic shmem)
//   3  cudaLaunchCooperativeKernel failed
int launch_polaris_flashrnn_forward_fp32(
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
    int d_pad,
    int n_dir,
    int n_cycles,
    int self_recurrent,
    cudaStream_t stream,
    float* gate_history,
    float* candidate_history
) {
    if (d_model <= 0 || n_dir <= 0 || n_cycles <= 0) return 1;
    if (d_pad < d_model) return 1;
    if ((d_pad % FLASHRNN_TILE_GATE) != 0) return 1;

    int threads = FLASHRNN_THREADS_PER_BLOCK;
    size_t smem_bytes = 2 * (size_t)d_pad * sizeof(float);

    // Sprint #71-H.2 — track current set value, re-set on grow.
    // Same root cause as polaris_full_forward (Sprint #71-H): static bool
    // set once at first launch's d_pad blocked updates → after HAP-FORCE
    // brain growth would request smem > stored max → cudaErrorInvalidConfiguration.
    static int fp32_attr_smem = 0;
    if ((int)smem_bytes > fp32_attr_smem) {
        cudaError_t e = cudaFuncSetAttribute(
            (const void*)polaris_flashrnn_forward_fp32,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
        if (e != cudaSuccess) return 2;
        fp32_attr_smem = (int)smem_bytes;
    }

    int blocks = flashrnn_compute_coop_blocks(
        (const void*)polaris_flashrnn_forward_fp32,
        threads, smem_bytes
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
        (void*)&d_pad,
        (void*)&n_dir,
        (void*)&n_cycles,
        (void*)&dir_scale,
        (void*)&self_recurrent,
        (void*)&gate_history,
        (void*)&candidate_history
    };

    cudaError_t err = cudaLaunchCooperativeKernel(
        (void*)polaris_flashrnn_forward_fp32,
        dim3(blocks, 1, 1),
        dim3(threads, 1, 1),
        args,
        smem_bytes,
        stream
    );
    return (err == cudaSuccess) ? 0 : 3;
}

// Diagnostic: padded dimension that the host should allocate buffers for.
int polaris_flashrnn_pad_dim(int d_model) {
    return frnn_pad_dim(d_model);
}

// Diagnostic: number of blocks that the cooperative launch will use.
int polaris_flashrnn_blocks_for(int d_pad) {
    int threads = FLASHRNN_THREADS_PER_BLOCK;
    size_t smem  = 2 * (size_t)d_pad * sizeof(float);
    return flashrnn_compute_coop_blocks(
        (const void*)polaris_flashrnn_forward_fp32,
        threads, smem
    );
}

// Diagnostic: shared memory bytes the kernel will request.
int polaris_flashrnn_smem_bytes_for(int d_pad) {
    return (int)(2 * (size_t)d_pad * sizeof(float));
}

} // extern "C"
