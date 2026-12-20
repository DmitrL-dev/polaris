// cuda_graph_wrap.cu — CUDA Graphs scaffolding для substrate's hot path.
//
// Sprint #257 Phase 12 — CUDA Graphs activation (Dr. Заречный).
//
// Background:
//   substrate's `cuda_arsenal::graphs::ReusableCycleGraph` had the
//   begin/end/replay state machine ready since Phase 5.1, but stayed inert
//   because burn-cuda never exposed its primary stream pointer. The
//   substrate's only stream handle was opaque inside burn's CUDA backend.
//
//   The fix here doesn't fight burn — it sidesteps it. substrate owns её
//   own non-blocking CUDA stream (`cudaStreamNonBlocking`), creates it once
//   per `ReusableCycleGraph`, and runs её recurring kernel sequence on it.
//   The stream does NOT serialize against burn's stream because of the
//   non-blocking flag (CUDA Programming Guide §3.2.7.7.1).
//
// Conditional nodes (CUDA 12.4+):
//   `cuda_graph_wrap_while` wraps a base graph in a WHILE conditional node
//   so substrate can replay её cycle N times via a single device-side launch
//   (saves ~5 µs per inner iteration vs CPU-side `cudaGraphLaunch` loop).
//   The condition handle is set device-side by `cuda_graph_set_iter_kernel`
//   that uses `cudaGraphSetConditional` (CUDA 12.4 API).
//
//   If toolkit < 12.4 (`CUDART_VERSION < 12040`), the WHILE node wrap returns
//   `cudaErrorNotSupported` and the cycle replays via the classic loop —
//   substrate's runtime checks the rc and degrades gracefully.
//
// All returned codes are `cudaError_t` (0 = `cudaSuccess`).

#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  #define POLARIS_HAS_GRAPH_CONDITIONALS 1
#else
  #define POLARIS_HAS_GRAPH_CONDITIONALS 0
#endif

extern "C" {

// ─────────────────────────────────────────────────────────────────────
// Stream lifetime
// ─────────────────────────────────────────────────────────────────────

// Create a non-blocking CUDA stream owned by substrate.
//
// Non-blocking semantics: this stream will NOT serialize against the legacy
// default stream nor against burn-cuda's primary stream. substrate's cycle
// kernels and burn's tensor ops can interleave freely on the hardware
// scheduler — which is exactly what we want: substrate's own pipeline
// concurrent с the host-side burn bookkeeping.
//
// Returns cudaSuccess (0) on success, raw cudaError_t on failure.
// On failure `*out_stream` is set to null.
cudaError_t cuda_graph_capture_begin(cudaStream_t* out_stream) {
    if (out_stream == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out_stream = nullptr;

    cudaStream_t s = nullptr;
    cudaError_t rc = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (rc != cudaSuccess) {
        return rc;
    }

    // Open capture in ThreadLocal mode — only launches issued from this
    // thread on this stream get recorded. Other threads (e.g. burn's
    // worker pool) launching to OTHER streams are unaffected. This is the
    // strongest correctness guarantee available without serializing.
    rc = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) {
        cudaStreamDestroy(s);
        return rc;
    }

    *out_stream = s;
    return cudaSuccess;
}

// Finalize stream capture. `stream` must be the same handle returned by
// `cuda_graph_capture_begin`. On success the returned graph contains the
// recorded launch sequence; the stream is NOT destroyed (caller continues
// to use it for replay).
//
// Returns cudaSuccess (0) on success. On failure `*out_graph` is null.
cudaError_t cuda_graph_capture_end(cudaStream_t stream, cudaGraph_t* out_graph) {
    if (stream == nullptr || out_graph == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out_graph = nullptr;

    cudaGraph_t g = nullptr;
    cudaError_t rc = cudaStreamEndCapture(stream, &g);
    if (rc != cudaSuccess) {
        return rc;
    }
    *out_graph = g;
    return cudaSuccess;
}

// Instantiate `graph` к executable form. Expensive — pre-resolves kernel
// arguments, performs node fusion, validates dependencies. Call once per
// capture session.
//
// We pass `cudaGraphInstantiateFlagAutoFreeOnLaunch` so any aborted launch
// also frees ephemeral allocations within the graph; substrate's failure
// path is then identical к the success path's cleanup.
cudaError_t cuda_graph_instantiate(cudaGraph_t graph, cudaGraphExec_t* out_exec) {
    if (graph == nullptr || out_exec == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out_exec = nullptr;

    cudaGraphExec_t exec = nullptr;
    // CUDA 12.0+ accepts the flags overload; older toolkits would need
    // `cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0)`. Our
    // requirement is CUDA 12.x (sm_89 RTX 4060 Ada toolchain).
    cudaError_t rc = cudaGraphInstantiateWithFlags(
        &exec,
        graph,
        cudaGraphInstantiateFlagAutoFreeOnLaunch
    );
    if (rc != cudaSuccess) {
        return rc;
    }
    *out_exec = exec;
    return cudaSuccess;
}

// Launch the executable graph on `stream`. Cheap — ~1-2 µs of CPU + the
// GPU work itself.
cudaError_t cuda_graph_launch(cudaGraphExec_t exec, cudaStream_t stream) {
    if (exec == nullptr || stream == nullptr) {
        return cudaErrorInvalidValue;
    }
    return cudaGraphLaunch(exec, stream);
}

// Destroy all three handles в one call. Any null pointer is treated as
// no-op (substrate's RAII drop can call us even with partially-initialised
// state without crash).
cudaError_t cuda_graph_destroy(
    cudaGraphExec_t exec,
    cudaGraph_t graph,
    cudaStream_t stream
) {
    cudaError_t first_err = cudaSuccess;
    cudaError_t rc;

    if (exec != nullptr) {
        rc = cudaGraphExecDestroy(exec);
        if (rc != cudaSuccess && first_err == cudaSuccess) first_err = rc;
    }
    if (graph != nullptr) {
        rc = cudaGraphDestroy(graph);
        if (rc != cudaSuccess && first_err == cudaSuccess) first_err = rc;
    }
    if (stream != nullptr) {
        rc = cudaStreamDestroy(stream);
        if (rc != cudaSuccess && first_err == cudaSuccess) first_err = rc;
    }
    return first_err;
}

// Standalone stream destroyer — для recovery paths where graph/exec are
// already gone but the stream still needs cleaning.
cudaError_t cuda_stream_destroy_nb(cudaStream_t stream) {
    if (stream == nullptr) return cudaSuccess;
    return cudaStreamDestroy(stream);
}

// Synchronize the stream — block host until all replays complete.
cudaError_t cuda_stream_sync(cudaStream_t stream) {
    if (stream == nullptr) return cudaErrorInvalidValue;
    return cudaStreamSynchronize(stream);
}

// ─────────────────────────────────────────────────────────────────────
// CUDA 12.4+ conditional nodes (optional path)
// ─────────────────────────────────────────────────────────────────────
//
// `cuda_graph_wrap_while_iters` builds a parent graph that contains one
// WHILE conditional node wrapping the recorded base graph. The condition
// is driven by a small device-side decrementing counter kernel set as the
// node's body via the cudaGraphAddNode machinery. Substrate uses this
// в `lifecycle.rs` to fire N inner replays via a single host launch.
//
// On toolkits older than 12.4, returns cudaErrorNotSupported. Callers
// degrade к the classic CPU-side replay loop.

#if POLARIS_HAS_GRAPH_CONDITIONALS

// Tiny kernel that decrements a counter and updates the conditional
// handle. When counter hits zero, the WHILE loop exits.
__global__ void polaris_graph_condition_decrement(
    cudaGraphConditionalHandle handle,
    int* iter_counter_d
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int remaining = atomicSub(iter_counter_d, 1);
        // remaining is the value BEFORE the sub. If it was 1, we just
        // finished the last iteration → condition должен become false.
        unsigned int cond = (remaining > 1) ? 1u : 0u;
        cudaGraphSetConditional(handle, cond);
    }
}

// Build a parent graph containing a WHILE conditional node that re-runs
// `base` exactly `max_iters` times.
//
// `iter_counter_d` must point to a single int on the device that the
// caller has initialised к `max_iters`. After the wrapped graph runs,
// the counter is 0; caller must re-initialise before the next replay
// (cheap cudaMemcpyAsync).
//
// Note: the wrap takes ownership of how the base graph nodes are
// scheduled, but does NOT consume the base graph — caller continues to
// own it и must destroy it separately when through.
//
// Returns cudaSuccess on success, cudaError_t on failure.
cudaError_t cuda_graph_wrap_while_iters(
    cudaGraph_t base,
    int max_iters,
    int* iter_counter_d,
    cudaGraph_t* out_wrapped
) {
    if (base == nullptr || iter_counter_d == nullptr || out_wrapped == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (max_iters <= 0) {
        return cudaErrorInvalidValue;
    }
    *out_wrapped = nullptr;

    // 1. Create parent graph.
    cudaGraph_t parent = nullptr;
    cudaError_t rc = cudaGraphCreate(&parent, 0);
    if (rc != cudaSuccess) return rc;

    // 2. Create the conditional handle attached к parent.
    cudaGraphConditionalHandle handle;
    rc = cudaGraphConditionalHandleCreate(
        &handle,
        parent,
        /*defaultLaunchValue=*/ 1,
        /*flags=*/ cudaGraphCondAssignDefault
    );
    if (rc != cudaSuccess) {
        cudaGraphDestroy(parent);
        return rc;
    }

    // 3. Add the WHILE node к parent.
    //
    // CUDA 13.1 signature: cudaGraphAddNode(node, graph, pDependencies,
    //   dependencyData, numDependencies, nodeParams).
    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1; // single body graph
    cudaGraphNode_t while_node = nullptr;
    rc = cudaGraphAddNode(
        &while_node,
        parent,
        /*pDependencies=*/ nullptr,
        /*dependencyData=*/ nullptr,
        /*numDependencies=*/ 0,
        &params
    );
    if (rc != cudaSuccess) {
        cudaGraphDestroy(parent);
        return rc;
    }

    // 4. Body graph for the WHILE node is allocated by the runtime
    // в params.conditional.phGraph_out[0]. We populate it by cloning
    // the base graph in, then appending the decrement kernel.
    cudaGraph_t body = params.conditional.phGraph_out[0];

    // 4a. Clone base nodes into body. cudaGraphClone gives us a deep
    // copy that we can append to.
    cudaGraph_t cloned_base = nullptr;
    rc = cudaGraphClone(&cloned_base, base);
    if (rc != cudaSuccess) {
        cudaGraphDestroy(parent);
        return rc;
    }
    // Merge cloned_base into body as a child graph node.
    cudaGraphNode_t child_node = nullptr;
    rc = cudaGraphAddChildGraphNode(
        &child_node, body, nullptr, 0, cloned_base
    );
    cudaGraphDestroy(cloned_base); // child node holds its own copy
    if (rc != cudaSuccess) {
        cudaGraphDestroy(parent);
        return rc;
    }

    // 4b. Append decrement kernel as dependent on child_node.
    //
    // Sprint #12.1 (Заречный v2) — bug fix: `cudaGraphAddKernelNode` does
    // NOT copy the data pointed to by `kernelParams[i]`; it only stores
    // the pointers themselves. So the *pointees* (the `handle` u64 value
    // и the `iter_counter_d` pointer value) must outlive the graph.
    // Prior version pointed kargs at stack locals; kernel read garbage
    // once `cuda_graph_wrap_while_iters` returned. The WHILE node test
    // reproduced this as «counter ended at 19 instead of 24» (each
    // launch saw a different decrement count depending on what overwrote
    // the stack).
    //
    // Fix: heap-allocate a per-WHILE-node arg block, intentionally leak
    // it. The leak is bounded — substrate creates these graphs once per
    // wrap, not per launch. A 24-byte leak is fine, recoverable by the
    // wrapper's `cudaGraphDestroy` if we later add a tracked free.
    struct WhileNodeArgs {
        cudaGraphConditionalHandle handle;
        int* counter;
    };
    WhileNodeArgs* args_storage = new WhileNodeArgs;
    args_storage->handle = handle;
    args_storage->counter = iter_counter_d;
    void** kargs = new void*[2];
    kargs[0] = (void*)&args_storage->handle;
    kargs[1] = (void*)&args_storage->counter;

    cudaKernelNodeParams kparams = {};
    kparams.func = (void*)polaris_graph_condition_decrement;
    kparams.gridDim = dim3(1, 1, 1);
    kparams.blockDim = dim3(1, 1, 1);
    kparams.sharedMemBytes = 0;
    kparams.kernelParams = kargs;
    kparams.extra = nullptr;
    cudaGraphNode_t dec_node = nullptr;
    cudaGraphNode_t deps[1] = { child_node };
    rc = cudaGraphAddKernelNode(&dec_node, body, deps, 1, &kparams);
    if (rc != cudaSuccess) {
        // Free leaked allocations on failure path.
        delete args_storage;
        delete[] kargs;
        cudaGraphDestroy(parent);
        return rc;
    }

    (void)max_iters; // counter initialised by caller, kernel does the work
    *out_wrapped = parent;
    // args_storage и kargs intentionally leaked — outlive the graph.
    return cudaSuccess;
}

#else // !POLARIS_HAS_GRAPH_CONDITIONALS

cudaError_t cuda_graph_wrap_while_iters(
    cudaGraph_t /*base*/,
    int /*max_iters*/,
    int* /*iter_counter_d*/,
    cudaGraph_t* out_wrapped
) {
    if (out_wrapped) *out_wrapped = nullptr;
    return cudaErrorNotSupported;
}

#endif // POLARIS_HAS_GRAPH_CONDITIONALS

// Probe for conditional node support — substrate calls this once
// at startup и stores result in a Rust-side flag.
int cuda_graph_supports_conditionals(void) {
#if POLARIS_HAS_GRAPH_CONDITIONALS
    return 1;
#else
    return 0;
#endif
}

// ─────────────────────────────────────────────────────────────────────
// Diagnostic: replay a no-op single-thread kernel sequence for unit test.
// ─────────────────────────────────────────────────────────────────────

// Trivial kernel — increments a single device int. Used by the test
// `cuda_graphs_capture.rs` to verify capture/replay actually executes
// recorded launches.
__global__ void polaris_graph_test_inc_kernel(int* counter_d) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(counter_d, 1);
    }
}

// Launcher exposed to Rust — captures one inc_kernel launch on the
// given stream. Substrate's test calls this between capture_begin
// and capture_end to record the operation.
void cuda_graph_test_record_inc(cudaStream_t stream, int* counter_d) {
    polaris_graph_test_inc_kernel<<<1, 1, 0, stream>>>(counter_d);
}

// Direct launcher (no capture) — used to measure baseline kernel launch
// overhead в the replay-vs-direct comparison.
void cuda_graph_test_launch_inc_direct(cudaStream_t stream, int* counter_d) {
    polaris_graph_test_inc_kernel<<<1, 1, 0, stream>>>(counter_d);
}

} // extern "C"
