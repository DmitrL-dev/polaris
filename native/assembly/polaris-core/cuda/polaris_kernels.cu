// polaris_kernels.cu — HPC-Ops inspired CUDA micro-kernels for Polaris
// Phase 0: Fast math + warp-level primitives for SM89 (RTX 4060 Ada Lovelace)
//
// Source: Adapted from Tencent HPC-Ops utils.cuh
// License: BSD-3-Clause (Tencent)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

extern "C" {

// ============================
//    Fast Math (PTX inline)
// ============================

// Fast exp using hardware ex2.approx instruction
// ~2-3x faster than standard expf, sufficient precision for neural nets
__device__ __forceinline__ float fast_expf(float x) {
    const float LOG2E = 1.4426950408889634f;
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

// Fast reciprocal using hardware rcp.approx
__device__ __forceinline__ float fast_rcpf(float x) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// Fast sigmoid: σ(x) = 1 / (1 + e^(-x))
__device__ __forceinline__ float fast_sigmoid(float x) {
    return fast_rcpf(1.0f + fast_expf(-x));
}

// Fast SiLU (Swish): x * σ(x) — used in gated_update
__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_rcpf(1.0f + fast_expf(-x));
}

// Fast tanh approximation: tanh(x) = 2σ(2x) - 1
__device__ __forceinline__ float fast_tanhf(float x) {
    return 2.0f * fast_sigmoid(2.0f * x) - 1.0f;
}

// Fast inverse square root (for gradient norm)
__device__ __forceinline__ float fast_rsqrtf(float x) {
    float r;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// ============================
//    Warp-level Reductions
// ============================

// Full warp reduce sum (32 threads → 1 value)
// 5 shuffle instructions instead of 31 additions
__device__ __forceinline__ float warp_reduce_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_down_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// Full warp reduce max
__device__ __forceinline__ float warp_reduce_max(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x = fmaxf(x, __shfl_down_sync(0xFFFFFFFF, x, offset));
    }
    return x;
}

// XOR-based reduce sum (all threads get result)
__device__ __forceinline__ float warp_reduce_sum_xor(float x) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        x += __shfl_xor_sync(0xFFFFFFFF, x, offset);
    }
    return x;
}

// ============================
//    Polaris-specific Kernels
// ============================

// Kernel: Fast activation for gated_update
// Replaces: gate = sigmoid(input + recurrent + bias)
//           candidate = tanh(input_proj)
// Input:  input_proj[d], recurrent_proj[d], bias[d]
// Output: gate[d], candidate[d]
__global__ void polaris_gated_activation(
    const float* __restrict__ input_proj,
    const float* __restrict__ recurrent_proj,
    const float* __restrict__ bias,
    float* __restrict__ gate,
    float* __restrict__ candidate,
    int d_model
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d_model) {
        float raw = input_proj[idx] + recurrent_proj[idx] + bias[idx];
        gate[idx] = fast_sigmoid(raw);
        candidate[idx] = fast_tanhf(input_proj[idx]);
    }
}

// Kernel: Gated recurrence h_new = gate * h + (1-gate) * candidate
__global__ void polaris_gated_update(
    const float* __restrict__ gate,
    const float* __restrict__ h_prev,
    const float* __restrict__ candidate,
    float* __restrict__ h_new,
    int d_model
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d_model) {
        float g = gate[idx];
        h_new[idx] = g * h_prev[idx] + (1.0f - g) * candidate[idx];
    }
}

// Kernel: Gradient norm computation using warp reduce
// Returns squared norm; caller takes sqrt on CPU or in separate kernel
__global__ void polaris_grad_norm_sq(
    const float* __restrict__ grad,
    float* __restrict__ norm_sq,
    int d_model
) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    
    // Each thread loads and squares its element
    float val = (idx < d_model) ? grad[idx] * grad[idx] : 0.0f;
    
    // Warp-level reduce
    val = warp_reduce_sum(val);
    
    // Write warp results to shared memory
    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) sdata[warp_id] = val;
    __syncthreads();
    
    // Final reduction across warps (first warp only)
    int num_warps = (blockDim.x + 31) / 32;
    if (tid < num_warps) {
        val = sdata[tid];
    } else {
        val = 0.0f;
    }
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
        if (tid == 0) {
            atomicAdd(norm_sq, val);
        }
    }
}

// Kernel: Gradient clipping (in-place)
__global__ void polaris_grad_clip(
    float* __restrict__ grad,
    float clip_norm,
    float actual_norm,
    int d_model
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d_model && actual_norm > clip_norm) {
        grad[idx] *= clip_norm * fast_rcpf(actual_norm);
    }
}

// Kernel: Prediction error = mean((h_new - h_prev)^2)
__global__ void polaris_prediction_error(
    const float* __restrict__ h_new,
    const float* __restrict__ h_prev,
    float* __restrict__ error_sum,
    int d_model
) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    
    float diff = (idx < d_model) ? (h_new[idx] - h_prev[idx]) : 0.0f;
    float val = diff * diff;
    
    val = warp_reduce_sum(val);
    
    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) sdata[warp_id] = val;
    __syncthreads();
    
    int num_warps = (blockDim.x + 31) / 32;
    if (tid < num_warps) val = sdata[tid]; else val = 0.0f;
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
        if (tid == 0) atomicAdd(error_sum, val);
    }
}

// Kernel: Myelin-masked weight update
// w[i][j] += delta[i][j] * lr * (myelin[i][j] < 0.5 ? 1.0 : 0.0)
__global__ void polaris_masked_weight_update(
    float* __restrict__ weights,
    const float* __restrict__ delta,
    const float* __restrict__ myelin,
    float lr,
    int size  // d_model * d_model
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float mask = (myelin[idx] < 0.5f) ? 1.0f : 0.0f;
        weights[idx] += delta[idx] * lr * mask;
    }
}

// ============================
//  HPC-Ops Phase 1: Fused Kernels
// ============================

// Fused Gate + Update: 3 operations → 1 kernel, 0 intermediate buffers
// Replaces: polaris_gated_activation + polaris_gated_update (2 launches → 1)
// Inspired by: HPC-Ops activation.cu fused silu+mul pattern
//
// gate = sigmoid(input_proj + recurrent_proj + bias)
// candidate = tanh(input_proj)
// h_new = gate * h_prev + (1 - gate) * candidate
__global__ void polaris_fused_gate_and_update(
    const float* __restrict__ input_proj,
    const float* __restrict__ recurrent_proj,
    const float* __restrict__ bias,
    const float* __restrict__ h_prev,
    float* __restrict__ h_new,
    int d_model)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model) return;

    float gate_val = input_proj[i] + recurrent_proj[i] + bias[i];
    gate_val = fast_sigmoid(gate_val);

    float candidate = fast_tanhf(input_proj[i]);

    h_new[i] = gate_val * h_prev[i] + (1.0f - gate_val) * candidate;
}

// Fused Forward + Error: full forward step + prediction error in 1 kernel
// Replaces: gated_activation + gated_update + prediction_error (3 launches → 1)
// Uses warp-level reduction for error accumulation (from HPC-Ops utils.cuh)
//
// Per-thread: compute gate, candidate, h_new, squared_diff
// Then: warp_reduce_sum → shared memory → final atomicAdd for error
__global__ void polaris_fused_forward_error(
    const float* __restrict__ input_proj,
    const float* __restrict__ recurrent_proj,
    const float* __restrict__ bias,
    const float* __restrict__ h_prev,
    float* __restrict__ h_new,
    float* __restrict__ gate_out,      // optional: store gate for BPTT (NULL = skip)
    float* __restrict__ candidate_out, // optional: store candidate for BPTT (NULL = skip)
    float* __restrict__ error_sum,     // output: sum of (h_new - h_prev)^2
    int d_model)
{
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    float diff_sq = 0.0f;

    if (i < d_model) {
        // 1. Fused gate computation
        float raw = input_proj[i] + recurrent_proj[i] + bias[i];
        float gate = fast_sigmoid(raw);
        float candidate = fast_tanhf(input_proj[i]);

        // 2. Gated update
        float h_old = h_prev[i];
        float h_val = gate * h_old + (1.0f - gate) * candidate;
        h_new[i] = h_val;

        // 3. Optional BPTT snapshot storage
        if (gate_out)      gate_out[i] = gate;
        if (candidate_out) candidate_out[i] = candidate;

        // 4. Prediction error: (h_new - h_prev)^2
        float diff = h_val - h_old;
        diff_sq = diff * diff;
    }

    // 5. Warp-level reduction for error (HPC-Ops pattern)
    diff_sq = warp_reduce_sum(diff_sq);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) sdata[warp_id] = diff_sq;
    __syncthreads();

    // Final reduction across warps
    int num_warps = (blockDim.x + 31) / 32;
    if (tid < num_warps) {
        diff_sq = sdata[tid];
    } else {
        diff_sq = 0.0f;
    }
    if (warp_id == 0) {
        diff_sq = warp_reduce_sum(diff_sq);
        if (tid == 0) {
            atomicAdd(error_sum, diff_sq);
        }
    }
}

// Standalone warp reduce sum kernel
// For gradient accumulation: reduces d_model floats → single scalar
// Uses 2-level reduction: warp shuffle → shared memory → atomicAdd
__global__ void polaris_warp_reduce_sum_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n)
{
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float val = (idx < n) ? input[idx] : 0.0f;

    // Warp-level reduce (HPC-Ops warp_reduce_sum_down pattern)
    val = warp_reduce_sum(val);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) sdata[warp_id] = val;
    __syncthreads();

    int num_warps = (blockDim.x + 31) / 32;
    if (tid < num_warps) val = sdata[tid]; else val = 0.0f;
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
        if (tid == 0) atomicAdd(output, val);
    }
}

// ============================
//    Host-callable wrappers
// ============================

// Audit CUDA-NULL-1 fix (Sprint #71-H.5):
// Без null-pointer guard в host wrappers любой случайный nullptr из Rust caller
// triggers illegal-memory-access kernel launch, contaminating CUDA context
// permanently (sticky). Все wrappers — void-return, поэтому caller не может
// detect skip, но crash > silent corruption + sticky context.

void launch_gated_activation(
    const float* input_proj, const float* recurrent_proj, const float* bias,
    float* gate, float* candidate, int d_model, cudaStream_t stream
) {
    if (!input_proj || !recurrent_proj || !bias || !gate || !candidate || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    polaris_gated_activation<<<blocks, threads, 0, stream>>>(
        input_proj, recurrent_proj, bias, gate, candidate, d_model
    );
}

void launch_gated_update(
    const float* gate, const float* h_prev, const float* candidate,
    float* h_new, int d_model, cudaStream_t stream
) {
    if (!gate || !h_prev || !candidate || !h_new || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    polaris_gated_update<<<blocks, threads, 0, stream>>>(
        gate, h_prev, candidate, h_new, d_model
    );
}

void launch_grad_norm_sq(
    const float* grad, float* norm_sq, int d_model, cudaStream_t stream
) {
    if (!grad || !norm_sq || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    int smem = ((threads + 31) / 32) * sizeof(float);
    polaris_grad_norm_sq<<<blocks, threads, smem, stream>>>(grad, norm_sq, d_model);
}

void launch_grad_clip(
    float* grad, float clip_norm, float actual_norm, int d_model, cudaStream_t stream
) {
    if (!grad || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    polaris_grad_clip<<<blocks, threads, 0, stream>>>(grad, clip_norm, actual_norm, d_model);
}

void launch_prediction_error(
    const float* h_new, const float* h_prev, float* error_sum,
    int d_model, cudaStream_t stream
) {
    if (!h_new || !h_prev || !error_sum || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    int smem = ((threads + 31) / 32) * sizeof(float);
    polaris_prediction_error<<<blocks, threads, smem, stream>>>(h_new, h_prev, error_sum, d_model);
}

void launch_masked_weight_update(
    float* weights, const float* delta, const float* myelin,
    float lr, int size, cudaStream_t stream
) {
    if (!weights || !delta || !myelin || size <= 0) return;
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    polaris_masked_weight_update<<<blocks, threads, 0, stream>>>(
        weights, delta, myelin, lr, size
    );
}

// --- HPC-Ops Fused Kernel Wrappers ---

void launch_fused_gate_and_update(
    const float* input_proj, const float* recurrent_proj, const float* bias,
    const float* h_prev, float* h_new, int d_model, cudaStream_t stream
) {
    if (!input_proj || !recurrent_proj || !bias || !h_prev || !h_new || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    polaris_fused_gate_and_update<<<blocks, threads, 0, stream>>>(
        input_proj, recurrent_proj, bias, h_prev, h_new, d_model
    );
}

void launch_fused_forward_error(
    const float* input_proj, const float* recurrent_proj, const float* bias,
    const float* h_prev, float* h_new,
    float* gate_out, float* candidate_out,
    float* error_sum, int d_model, cudaStream_t stream
) {
    if (!input_proj || !recurrent_proj || !bias || !h_prev || !h_new
        || !gate_out || !candidate_out || !error_sum || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    int smem = ((threads + 31) / 32) * sizeof(float);
    polaris_fused_forward_error<<<blocks, threads, smem, stream>>>(
        input_proj, recurrent_proj, bias, h_prev, h_new,
        gate_out, candidate_out, error_sum, d_model
    );
}

void launch_warp_reduce_sum(
    const float* input, float* output, int n, cudaStream_t stream
) {
    if (!input || !output || n <= 0) return;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    int smem = ((threads + 31) / 32) * sizeof(float);
    polaris_warp_reduce_sum_kernel<<<blocks, threads, smem, stream>>>(input, output, n);
}

// ============================
//  Predictive Coding Core Kernel
// ============================
// CLAPP hardware bridge: prediction + error + weight update in 1 kernel.
// Used by cell.rs::clapp_step() when GPU acceleration is available.
//
// Per thread (one per neuron i):
//   1. prediction[i] = sigmoid(dot(weights[i,:], input) + bias[i])
//   2. error[i] = prediction[i] - target[i]
//   3. weight_update[i,j] = -lr * hunger * error[i] * input[j]
//   4. Warp-reduce total_error for monitoring

__global__ void predictive_coding_core(
    const float* __restrict__ input,        // (d_model,)
    const float* __restrict__ weights,      // (d_model, d_model) row-major
    const float* __restrict__ bias,         // (d_model,)
    const float* __restrict__ target,       // (d_model,) actual next input
    float* __restrict__ prediction,         // (d_model,) output predictions
    float* __restrict__ error,              // (d_model,) prediction errors
    float* __restrict__ weight_update,      // (d_model, d_model) weight deltas
    float* __restrict__ total_error,        // (1,) scalar: sum of squared errors
    int d_model,
    float learning_rate,
    float hunger_factor
) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    float err_sq = 0.0f;

    if (i < d_model) {
        // 1. Compute prediction: weighted sum + bias + sigmoid
        float sum = bias[i];
        for (int j = 0; j < d_model; j++) {
            sum += weights[i * d_model + j] * input[j];
        }
        float pred = fast_sigmoid(sum);
        prediction[i] = pred;

        // 2. Prediction error
        float err = pred - target[i];
        error[i] = err;
        err_sq = err * err;

        // 3. Weight update: ΔW[i,j] = -lr * hunger * error[i] * input[j]
        float update_scale = -learning_rate * hunger_factor * err;
        for (int j = 0; j < d_model; j++) {
            weight_update[i * d_model + j] = update_scale * input[j];
        }
    }

    // 4. Warp-level reduction for total error monitoring
    err_sq = warp_reduce_sum(err_sq);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) sdata[warp_id] = err_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) / 32;
    if (tid < num_warps) err_sq = sdata[tid]; else err_sq = 0.0f;
    if (warp_id == 0) {
        err_sq = warp_reduce_sum(err_sq);
        if (tid == 0) atomicAdd(total_error, err_sq);
    }
}

void launch_predictive_coding_core(
    const float* input, const float* weights, const float* bias,
    const float* target,
    float* prediction, float* error, float* weight_update,
    float* total_error,
    int d_model, float learning_rate, float hunger_factor,
    cudaStream_t stream
) {
    // Audit CUDA-NULL-1 guard (Sprint #71-H.5).
    if (!input || !weights || !bias || !target || !prediction || !error
        || !weight_update || !total_error || d_model <= 0) return;
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    int smem = ((threads + 31) / 32) * sizeof(float);
    predictive_coding_core<<<blocks, threads, smem, stream>>>(
        input, weights, bias, target,
        prediction, error, weight_update, total_error,
        d_model, learning_rate, hunger_factor
    );
}

// ═══════════════════════════════════════════════════════════════════════
// Sprint #257 Omega — CUDA Stream lifecycle wrappers
// ═══════════════════════════════════════════════════════════════════════
//
// These wrap cudaStream_t lifetime for cuda_async_pipeline.rs. The stream
// pointer is opaque on the Rust side (void*); these wrappers handle the
// CUDA runtime API calls and error normalisation.

void* polaris_stream_create() {
    cudaStream_t stream;
    cudaError_t err = cudaStreamCreate(&stream);
    if (err != cudaSuccess) {
        return nullptr;
    }
    return reinterpret_cast<void*>(stream);
}

void polaris_stream_destroy(void* stream) {
    if (stream != nullptr) {
        cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
    }
}

int polaris_stream_synchronize(void* stream) {
    if (stream == nullptr) {
        // Null = default stream; sync via cudaDeviceSynchronize equivalent
        return static_cast<int>(cudaStreamSynchronize(0));
    }
    return static_cast<int>(cudaStreamSynchronize(
        reinterpret_cast<cudaStream_t>(stream)
    ));
}

int polaris_stream_query(void* stream) {
    if (stream == nullptr) {
        return static_cast<int>(cudaStreamQuery(0));
    }
    return static_cast<int>(cudaStreamQuery(
        reinterpret_cast<cudaStream_t>(stream)
    ));
}

} // extern "C"
