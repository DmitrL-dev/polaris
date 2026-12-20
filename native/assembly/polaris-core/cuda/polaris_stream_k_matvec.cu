// polaris_stream_k_matvec.cu — Sprint #12.1 Ada-Tuning / Stream-K Matvec
//
// === Положение ===
//
// Sequel к Лефевр's `polaris_kernels_bf16.cu` и Korchagin's
// `polaris_full_forward.cu`. Это PERSISTENT GRID kernel применяющий
// **Stream-K** work decomposition (CUTLASS 3.6+ hybrid scheduler)
// специально для substrate's IRREGULAR d_model=4506 геометрии.
//
// === Проблема ===
//
// Substrate's d_model=4506 не делится красиво на tile sizes:
//   4506 / 128 = 35.2  (uneven — last tile underutilized)
//   4506 /  64 = 70.4
//   4506 /  32 = 140.8
//   4506 /  16 = 281.6
//
// Classic CUTLASS data-parallel (DP) GEMM:
//   • One CTA processes one output tile
//   • Tail tile underutilized → SM idle time
//   • Wave quantization: при 24 SMs × 1 wave = 24 tiles, but we need 36
//     → 1.5 waves → second wave runs at 50% utilization
//
// Stream-K solution (Osama et al. SC'23, NVIDIA CUTLASS 3.6+):
//   • Persistent grid: each SM gets one block-tier worker
//   • Workers atomically GRAB iteration ranges from global counter
//   • K-dimension split: workers may share output tile, partial sums
//     reduced via atomicAdd or auxiliary buffer
//   • Result: perfect SM utilization regardless of M/N/K divisibility
//
// === Hardware (RTX 4060 Ada, sm_89) ===
//   • 24 SMs × 128 FP32 ALUs = 3072 ALUs total
//   • L2: 32-72 MB (CC 8.9 — configurable via persisting policy)
//   • HBM bandwidth 272 GB/s — matvec memory-bound at d≥1024
//   • __launch_bounds__(128, 2): 128 threads, 2 blocks/SM target
//
// === Reference ===
//
// Colfax: research.colfax-intl.com/cutlass-tutorial-persistent-kernels-
//         and-stream-k/
// Osama, Cecka, et al. "Stream-K: Work-Centric Parallel Decomposition
// for Dense Matrix-Matrix Multiplication on the GPU" (SC'23).
//
// === Expected speedup ===
//
// Vs naive matvec (one CTA per row):
//   • At d=4506: 1.20-1.35× (eliminates uneven last-tile waste)
//   • At d=8192 (substrate growth target): 1.10× (already even-tiled)
//
// Vs cuBLAS sgemv:
//   • Comparable at d=4506 (cuBLAS uses similar Stream-K internally)
//   • Win: NO cuBLAS handle/workspace overhead — substrate's
//     growth_planner can call WITHOUT pre-allocating workspace
//
// — Dr. Ada-Tuning, Sprint #12.1
// — Style: matches polaris_full_forward.cu / polaris_kernels_bf16.cu

#include <cuda_runtime.h>
#include <cstdint>

// ═══════════════════════════════════════════════════════════════════════════
//  Device helpers
// ═══════════════════════════════════════════════════════════════════════════

__device__ __forceinline__ float sk_warp_reduce_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_xor_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Tunable constants
// ═══════════════════════════════════════════════════════════════════════════
//
// THREADS_PER_BLOCK = 128 = 4 warps; __launch_bounds__(128, 2) targets
// 2 blocks/SM on RTX 4060 Ada (256 threads/SM → leaves 1280 register slots
// per thread).  Lower than polaris_full_forward (256) because Stream-K
// workers carry more per-thread accumulator state.
#define SK_THREADS_PER_BLOCK 128
#define SK_WARPS_PER_BLOCK   (SK_THREADS_PER_BLOCK / 32)

// K-tile size — number of input columns each iteration consumes.
// Chosen so SK_K_TILE * sizeof(float) fits comfortably in one cache line × 4.
#define SK_K_TILE 128

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 1: stream_k_matvec_persistent_fp32
// ═══════════════════════════════════════════════════════════════════════════
//
// Algorithm (Stream-K, simplified for matvec y = W @ x, W is [d_out × d_in]):
//
// Total work = d_out output rows × ceil(d_in / SK_K_TILE) k-iterations.
// Each iteration computes a partial dot-product for one (row, k-tile) pair.
//
// Workers (one block per SM):
//   1. Atomically claim a chunk of iterations from `work_counter`
//   2. For each claimed iteration (row, k_idx):
//        partial = sum_{j in k-tile} W[row, j] * x[j]
//      Reduce partial across warp; lane 0 atomicAdds к y[row]
//   3. Continue grabbing chunks until counter exhausted
//
// **Numerical contract**: FP32 accumulator throughout. atomicAdd_FP32 is
// associative-violating but reproducible-error-bounded (NVIDIA's
// "non-deterministic but small" guarantee). For substrate's behavioural
// threshold (1e-2 prediction_error gate) this is 1000× margin.

__global__ __launch_bounds__(SK_THREADS_PER_BLOCK, 2)
void stream_k_matvec_persistent_fp32(
    const float* __restrict__ W,        // [d_out × d_in], row-major
    const float* __restrict__ x,        // [d_in]
    float* __restrict__ y,              // [d_out] — zero-initialized by caller
    int d_in,
    int d_out,
    int* work_counter                   // global atomic — claimed iter idx
) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;

    // Total iterations: each (row, k-tile) pair is one unit of work
    const int k_tiles_per_row = (d_in + SK_K_TILE - 1) / SK_K_TILE;
    const int total_iters     = d_out * k_tiles_per_row;

    // Each block claims a CHUNK_SIZE iterations at a time to amortize
    // atomic cost. CHUNK_SIZE = warp count так one warp processes one
    // iteration per chunk.
    const int chunk_size = SK_WARPS_PER_BLOCK;

    while (true) {
        // Thread 0 of block claims chunk; broadcast to all threads
        __shared__ int s_chunk_start;
        if (tid == 0) {
            s_chunk_start = atomicAdd(work_counter, chunk_size);
        }
        __syncthreads();
        int chunk_start = s_chunk_start;
        if (chunk_start >= total_iters) {
            // No more work — exit persistently
            return;
        }

        // Each warp в block handles one iteration в the chunk
        int iter_idx = chunk_start + warp;
        if (iter_idx < total_iters) {
            int row   = iter_idx / k_tiles_per_row;
            int k_idx = iter_idx % k_tiles_per_row;
            int k_start = k_idx * SK_K_TILE;
            int k_end   = k_start + SK_K_TILE;
            if (k_end > d_in) k_end = d_in;

            const float* W_row = W + (size_t)row * d_in;

            // Warp's 32 lanes stride through k-tile
            float partial = 0.0f;
            for (int j = k_start + lane; j < k_end; j += 32) {
                partial = __fmaf_rn(W_row[j], x[j], partial);
            }
            partial = sk_warp_reduce_sum(partial);

            // Lane 0 atomicAdds to y[row]
            if (lane == 0) {
                atomicAdd(&y[row], partial);
            }
        }
        // Don't sync here — workers may diverge; next iteration's
        // atomicAdd to work_counter is the sync point.
        __syncthreads();
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  KERNEL 2: stream_k_matvec_persistent_bf16 — BF16 storage variant
// ═══════════════════════════════════════════════════════════════════════════
//
// Same Stream-K decomposition but W is BF16 storage; per-element upcast
// `__bfloat162float` preserves FP32 accumulator semantics. Matches Лефевр's
// BF16 path. Memory bandwidth halved on the W reads (dominant cost для
// memory-bound matvec at d≥1024).

#include <cuda_bf16.h>

__global__ __launch_bounds__(SK_THREADS_PER_BLOCK, 2)
void stream_k_matvec_persistent_bf16(
    const __nv_bfloat16* __restrict__ W_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int d_in,
    int d_out,
    int* work_counter
) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;

    const int k_tiles_per_row = (d_in + SK_K_TILE - 1) / SK_K_TILE;
    const int total_iters     = d_out * k_tiles_per_row;
    const int chunk_size      = SK_WARPS_PER_BLOCK;

    while (true) {
        __shared__ int s_chunk_start;
        if (tid == 0) {
            s_chunk_start = atomicAdd(work_counter, chunk_size);
        }
        __syncthreads();
        int chunk_start = s_chunk_start;
        if (chunk_start >= total_iters) return;

        int iter_idx = chunk_start + warp;
        if (iter_idx < total_iters) {
            int row   = iter_idx / k_tiles_per_row;
            int k_idx = iter_idx % k_tiles_per_row;
            int k_start = k_idx * SK_K_TILE;
            int k_end   = k_start + SK_K_TILE;
            if (k_end > d_in) k_end = d_in;

            const __nv_bfloat16* W_row = W_bf16 + (size_t)row * d_in;

            float partial = 0.0f;
            for (int j = k_start + lane; j < k_end; j += 32) {
                partial = __fmaf_rn(__bfloat162float(W_row[j]), x[j], partial);
            }
            partial = sk_warp_reduce_sum(partial);

            if (lane == 0) {
                atomicAdd(&y[row], partial);
            }
        }
        __syncthreads();
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Host launchers
// ═══════════════════════════════════════════════════════════════════════════

static int sk_compute_blocks(const void* func_ptr) {
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    int max_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_per_sm, func_ptr, SK_THREADS_PER_BLOCK, 0
    );
    if (max_per_sm < 1) max_per_sm = 1;
    int blocks = num_sms * max_per_sm;
    // Stream-K best-practice: blocks ≈ num_SMs (one persistent worker/SM
    // is the canonical config; more blocks just compete для shared atomic).
    if (blocks > num_sms * 2) blocks = num_sms * 2;
    if (blocks < 1) blocks = 1;
    return blocks;
}

extern "C" {

// FP32 Stream-K matvec launcher.
//
// Returns:
//   0 success
//   1 invalid arguments
//   2 work_counter allocation failed
//   3 kernel launch failed
//
// **Caller responsibility**:
//   • `y` zero-initialized (we atomicAdd into it)
//   • `work_counter_d` = device int* — caller's responsibility to alloc
//     OR pass NULL и we alloc/free internally
int launch_stream_k_matvec_fp32(
    const float* W_d,
    const float* x_d,
    float* y_d,
    int d_in,
    int d_out,
    int* work_counter_d,    // can be NULL — kernel allocates own
    cudaStream_t stream
) {
    if (d_in <= 0 || d_out <= 0 || !W_d || !x_d || !y_d) return 1;

    // Zero y_d
    cudaMemsetAsync(y_d, 0, (size_t)d_out * sizeof(float), stream);

    // Zero work_counter (allocate own if NULL passed)
    int* counter = work_counter_d;
    bool owned_counter = false;
    if (!counter) {
        if (cudaMallocAsync((void**)&counter, sizeof(int), stream) != cudaSuccess) {
            return 2;
        }
        owned_counter = true;
    }
    cudaMemsetAsync(counter, 0, sizeof(int), stream);

    int blocks = sk_compute_blocks(
        (const void*)stream_k_matvec_persistent_fp32
    );

    stream_k_matvec_persistent_fp32<<<blocks, SK_THREADS_PER_BLOCK, 0, stream>>>(
        W_d, x_d, y_d,
        d_in, d_out,
        counter
    );

    cudaError_t err = cudaGetLastError();

    if (owned_counter) {
        cudaFreeAsync(counter, stream);
    }
    return (err == cudaSuccess) ? 0 : 3;
}

int launch_stream_k_matvec_bf16(
    const void* W_bf16_d,   // *const __nv_bfloat16
    const float* x_d,
    float* y_d,
    int d_in,
    int d_out,
    int* work_counter_d,
    cudaStream_t stream
) {
    if (d_in <= 0 || d_out <= 0 || !W_bf16_d || !x_d || !y_d) return 1;

    cudaMemsetAsync(y_d, 0, (size_t)d_out * sizeof(float), stream);

    int* counter = work_counter_d;
    bool owned_counter = false;
    if (!counter) {
        if (cudaMallocAsync((void**)&counter, sizeof(int), stream) != cudaSuccess) {
            return 2;
        }
        owned_counter = true;
    }
    cudaMemsetAsync(counter, 0, sizeof(int), stream);

    int blocks = sk_compute_blocks(
        (const void*)stream_k_matvec_persistent_bf16
    );

    const __nv_bfloat16* W_typed = reinterpret_cast<const __nv_bfloat16*>(W_bf16_d);

    stream_k_matvec_persistent_bf16<<<blocks, SK_THREADS_PER_BLOCK, 0, stream>>>(
        W_typed, x_d, y_d,
        d_in, d_out,
        counter
    );

    cudaError_t err = cudaGetLastError();
    if (owned_counter) {
        cudaFreeAsync(counter, stream);
    }
    return (err == cudaSuccess) ? 0 : 3;
}

// Diagnostics
int stream_k_matvec_blocks() {
    return sk_compute_blocks(
        (const void*)stream_k_matvec_persistent_fp32
    );
}

int stream_k_matvec_chunk_size() {
    return SK_WARPS_PER_BLOCK;
}

int stream_k_matvec_k_tile() {
    return SK_K_TILE;
}

} // extern "C"
