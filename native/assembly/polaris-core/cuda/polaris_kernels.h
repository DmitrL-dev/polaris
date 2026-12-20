// polaris_kernels.h — C header for Rust FFI binding
// Exposes CUDA kernel launchers as extern "C" functions

#ifndef POLARIS_KERNELS_H
#define POLARIS_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* cudaStream_t;

// Gated activation: gate = sigmoid(input + recurrent + bias), candidate = tanh(input)
void launch_gated_activation(
    const float* input_proj, const float* recurrent_proj, const float* bias,
    float* gate, float* candidate, int d_model, cudaStream_t stream
);

// Gated update: h_new = gate * h + (1-gate) * candidate
void launch_gated_update(
    const float* gate, const float* h_prev, const float* candidate,
    float* h_new, int d_model, cudaStream_t stream
);

// Gradient norm squared (reduction with warp primitives)
void launch_grad_norm_sq(
    const float* grad, float* norm_sq, int d_model, cudaStream_t stream
);

// Gradient clipping
void launch_grad_clip(
    float* grad, float clip_norm, float actual_norm, int d_model, cudaStream_t stream
);

// Prediction error: sum((h_new - h_prev)^2)
void launch_prediction_error(
    const float* h_new, const float* h_prev, float* error_sum,
    int d_model, cudaStream_t stream
);

// Myelin-masked weight update: w += delta * lr * (myelin < 0.5)
void launch_masked_weight_update(
    float* weights, const float* delta, const float* myelin,
    float lr, int size, cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif // POLARIS_KERNELS_H
