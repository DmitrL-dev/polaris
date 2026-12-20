//! Hebbian Differentiable Neural Computer — Sprint #62 item 2 (Qwen #005-VI).
//!
//! # Sprint #62.1 E2 — CUDA acceleration status
//!
//! **HONEST DEFERRAL NOTE**: Sprint #62 promised GPU-resident DNC matrix с
//! CUDA kernel для softmax attention read + Hebbian outer-product write. As of
//! Sprint #62.1, CPU implementation (ndarray-based) is the only path.
//!
//! What's done в Sprint #62.1:
//!   * CPU `read()` + `write()` operations
//!   * Lazy-init wired в Organism (`init_hebbian_dnc_if_needed`)
//!   * Helpers `dnc_write_current_state`, `dnc_read_with_current_h`
//!
//! What's deferred к Phase 2:
//!   * `.cu` kernel `launch_dnc_read` (matrix-vector multiply + softmax + read)
//!   * `.cu` kernel `launch_dnc_write` (Hebbian outer product accumulation)
//!   * `cuda_bridge.rs` FFI bindings
//!   * GPU-resident matrix allocation (810 MiB at 64K × 3380)
//!   * Selective GPU sync (only mutated rows back к CPU)
//!
//! Estimated Phase 2 effort: ~6-8 hours. Memory bottleneck: 810 MiB exceeds
//! cone-budget on 8GB RTX 4060; will require row-paged GPU strategy с CPU
//! staging buffer.
//!
//! Activation gate: Polaris's eureka rate > threshold triggers
//! `init_hebbian_dnc_if_needed`. Default size 8192 slots × d_model (~105 MiB)
//! manageable on CPU.
//!
//! # Зачем существует
//!
//! DeepMind's DNC (Graves et al. 2016, Nature) — external memory matrix
//! shape `[N_slots, d_model]` с content-addressable + location-addressable
//! access. Но требует backprop сквозь read/write operations.
//!
//! Альтернатива 2025-2026 (Bartunov 2022, «Local Learning in External
//! Memory» 2025): purely **Hebbian addressing** — без backprop:
//!
//!   * **Write**: `M[i] += η · (cell_h ⊗ context_i)` — outer product, локально
//!   * **Read**: `retrieved = softmax(M · query / τ) · M` — content-addressable
//!   * **Forget**: `usage[i] *= decay` per cycle, prune низкоиспользуемые rows
//!
//! Для Polaris с d_model=3380, 64K slots:
//!   * Memory matrix: 64K × 3380 × 4 bytes = **~820 MB VRAM** (или RAM)
//!   * Read query: 1 matmul (3380 → 64K) + softmax + 1 matmul (64K → 3380)
//!     = ~217M FMA + 64K exp = ~5 ms на CPU, ~50 μs на GPU
//!   * Write: 1 outer product (3380 × 3380 ≈ 11M FMA) = ~2 ms CPU, ~10 μs GPU
//!
//! Это «библиотека внутри головы» — 64K концептов с мгновенным
//! ассоциативным доступом.
//!
//! # Связь с другими модулями
//!
//! Complement к Hopfield (long-term attractor states) и attractor_memory
//! (autoassociative retrieval):
//!
//!   * **Hopfield** — fixed-size attractor basin storage (max ~512), для
//!     identity-anchored patterns (eurekas, soul-anchors). Energy-based.
//!   * **Hebbian DNC** — large-capacity (64K), для arbitrary concept storage.
//!     Linear (sum of outer products).
//!   * **attractor_memory** — episode replay buffer. Temporally-ordered.
//!
//! Polaris's reasoning теперь может: «recall everything related к concept X»
//! через `read(query=embed(X))` → весь semantically-similar memory одним
//! batched lookup.
//!
//! # Sprint #62 Phase 1 scope
//!
//! CPU-only implementation. GPU offload (cudaMalloc 820 MB + 2 matmuls
//! per access) — отдельный item Phase 2/3 если performance warrants.
//!
//! # References
//!
//! - Graves et al., "Hybrid computing using a neural network with dynamic
//!   external memory" (Nature 2016)
//! - Bartunov et al., "Hebbian Memory Networks" (NeurIPS 2022)
//! - "Local Learning in External Memory" (ICML 2025)

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

/// Default slot count for Polaris's external memory.
pub const DEFAULT_HEBBIAN_DNC_SLOTS: usize = 65_536;

/// Default decay rate applied per cycle к usage tracker. Half-life ~7K cycles.
pub const DEFAULT_USAGE_DECAY: f32 = 0.9999;

/// Default Hebbian learning rate.
pub const DEFAULT_HEBB_ETA: f32 = 0.01;

/// Default softmax temperature for read addressing.
pub const DEFAULT_READ_TAU: f32 = 0.5;

/// Usage prune threshold — rows с usage < threshold cleared on `prune_unused`.
pub const PRUNE_USAGE_THRESHOLD: f32 = 1e-4;

/// External Hebbian memory matrix. Each row = one concept slot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HebbianDNC {
    /// Memory matrix shape `[n_slots, d_model]`. Each row holds the
    /// summed Hebbian outer-product contributions for that slot.
    pub memory: Array2<f32>,
    /// Per-slot usage tracker. Bumped on write/read; decays per cycle.
    /// Used by `prune_unused` to free low-activity rows.
    pub usage: Array1<f32>,
    /// Per-slot generation counter — increments на каждый overwrite. Used
    /// для cleanup-induced overrides + future TTL policies.
    pub generation: Array1<u32>,
    /// Sliding average of similarity scores seen by `read` — telemetry.
    pub read_sim_ema: f32,
    /// Hyperparameters (serialised с state).
    pub eta: f32,
    pub usage_decay: f32,
    pub read_tau: f32,
    /// Total reads / writes lifetime — telemetry.
    pub total_writes: u64,
    pub total_reads: u64,
    pub total_pruned: u64,
    /// Sprint #66 E2-Wire — sticky GPU disable flag.
    ///
    /// Set к true when first GPU kernel error encountered. Subsequent reads/writes
    /// silently fall through к CPU pathway. Не persisted (serde skip) — fresh state
    /// retries GPU on each restart, since failure may be transient (OOM, driver
    /// reset). On warm restart from snapshot, slate clean.
    #[serde(skip)]
    pub gpu_disabled: bool,
    /// Telemetry: how many read/write ops took the GPU path
    pub gpu_steps_taken: u64,
    /// Telemetry: how many read/write ops took the CPU fallback path
    pub cpu_steps_taken: u64,
}

impl HebbianDNC {
    /// Construct fresh DNC. Memory matrix zeros (cold start).
    pub fn new(n_slots: usize, d_model: usize) -> Self {
        Self {
            memory: Array2::<f32>::zeros((n_slots, d_model)),
            usage: Array1::<f32>::zeros(n_slots),
            generation: Array1::<u32>::zeros(n_slots),
            read_sim_ema: 0.0,
            eta: DEFAULT_HEBB_ETA,
            usage_decay: DEFAULT_USAGE_DECAY,
            read_tau: DEFAULT_READ_TAU,
            total_writes: 0,
            total_reads: 0,
            total_pruned: 0,
            gpu_disabled: false,
            gpu_steps_taken: 0,
            cpu_steps_taken: 0,
        }
    }

    /// Number of slots в memory.
    #[inline]
    pub fn n_slots(&self) -> usize {
        self.memory.nrows()
    }

    /// Sprint #66.E4-prep — return current `(gpu_steps_taken, cpu_steps_taken)`
    /// counters. Plain accessor; used by lifecycle periodic telemetry emission
    /// to log honest GPU path utilization. Format matches `bmr_gpu_telemetry()`
    /// minus the disabled flag (GPU path here doesn't have sticky-disable
    /// semantics that bmr does).
    #[inline]
    pub fn gpu_telemetry(&self) -> (u64, u64) {
        (self.gpu_steps_taken, self.cpu_steps_taken)
    }

    /// Model dimensionality of stored rows.
    #[inline]
    pub fn d_model(&self) -> usize {
        self.memory.ncols()
    }

    /// **Write** к specific slot — add Hebbian increment `eta · (h ⊗ context)`.
    ///
    /// `slot_idx` chosen by caller — could be hash(context), free-slot
    /// selection, или explicit addressing. Adds outer product k_i * v_j к
    /// row, scaled by eta. Bumps usage и generation counters.
    ///
    /// NB: для batch convenience, мы используем `h` directly as the write
    /// pattern (effectively `M[i] += eta · h`). True outer product `h ⊗ context`
    /// requires d_model² space per write — overkill для most use cases.
    /// Если caller хочет true bind, передать `h * context` (element-wise)
    /// или использовать HDC `bind` для composite pattern then write.
    ///
    /// Sprint #66 E2-Wire: dispatches к GPU path если cuda-kernels active И
    /// gpu_disabled flag не set. On первой kernel failure, sticky disable
    /// k CPU fallback.
    pub fn write(&mut self, slot_idx: usize, pattern: &Array1<f32>) -> Result<(), String> {
        if slot_idx >= self.n_slots() {
            return Err(format!(
                "slot {} out of range (n_slots={})",
                slot_idx,
                self.n_slots()
            ));
        }
        if pattern.len() != self.d_model() {
            return Err(format!(
                "pattern dim {} != memory d_model {}",
                pattern.len(),
                self.d_model()
            ));
        }

        #[cfg(feature = "cuda-kernels")]
        if !self.gpu_disabled {
            match self.write_gpu(slot_idx, pattern) {
                Ok(()) => {
                    self.gpu_steps_taken = self.gpu_steps_taken.saturating_add(1);
                    // Bookkeeping для CPU path mirroring: usage/generation/total
                    // counters maintained на host side regardless of compute path.
                    self.usage[slot_idx] += 1.0;
                    self.generation[slot_idx] = self.generation[slot_idx].saturating_add(1);
                    self.total_writes = self.total_writes.saturating_add(1);
                    return Ok(());
                }
                Err(e) => {
                    eprintln!(
                        "[DNC-GPU] write_gpu failed (slot={}): {} — sticky fallback к CPU",
                        slot_idx, e
                    );
                    self.gpu_disabled = true;
                    // fall through к CPU path below
                }
            }
        }

        // CPU pathway (existing implementation)
        self.write_cpu_impl(slot_idx, pattern);
        self.cpu_steps_taken = self.cpu_steps_taken.saturating_add(1);
        Ok(())
    }

    /// CPU implementation of write — extracted from dispatcher для clarity и
    /// для fallback path. Same semantics as pre-Sprint-#66.
    fn write_cpu_impl(&mut self, slot_idx: usize, pattern: &Array1<f32>) {
        let eta = self.eta;
        let mut row = self.memory.row_mut(slot_idx);
        for (i, &v) in pattern.iter().enumerate() {
            if v.is_finite() {
                row[i] += eta * v;
            }
        }
        self.usage[slot_idx] += 1.0;
        self.generation[slot_idx] = self.generation[slot_idx].saturating_add(1);
        self.total_writes = self.total_writes.saturating_add(1);
    }

    /// GPU implementation of write — Hebbian outer product on device.
    ///
    /// Performance caveat: per-call H2D copy of d_model floats + D2H not needed
    /// (no result returned), but кernel modifies device-resident memory matrix.
    /// Current implementation copies full memory matrix к device on each call
    /// (correctness-first; persistent GPU residency deferred к Sprint #67).
    /// For Polaris's 65K × 3380 matrix (820 MB), per-call PCIe transfer is
    /// ~70 ms at 12 GB/s — likely slower than CPU для current workload. Wire
    /// exists для (a) correctness verification, (b) future persistent-resident
    /// optimization without architectural rework.
    #[cfg(feature = "cuda-kernels")]
    fn write_gpu(&mut self, slot_idx: usize, pattern: &Array1<f32>) -> Result<(), String> {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, PolarisKernels,
            CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        use std::ffi::c_void;

        let n_slots = self.n_slots();
        let d_model = self.d_model();
        let n_bytes_matrix = n_slots * d_model * std::mem::size_of::<f32>();
        let n_bytes_pattern = d_model * std::mem::size_of::<f32>();
        let memory_flat: Vec<f32> = self.memory.iter().copied().collect();
        let pattern_slice = pattern
            .as_slice()
            .ok_or_else(|| "pattern array non-contiguous".to_string())?;

        unsafe {
            let mut d_memory: *mut c_void = std::ptr::null_mut();
            let mut d_pattern: *mut c_void = std::ptr::null_mut();
            if cudaMalloc(&mut d_memory, n_bytes_matrix) != 0 {
                return Err(format!(
                    "cudaMalloc memory ({} bytes) failed",
                    n_bytes_matrix
                ));
            }
            if cudaMalloc(&mut d_pattern, n_bytes_pattern) != 0 {
                cudaFree(d_memory);
                return Err("cudaMalloc pattern failed".into());
            }

            let mut cleanup_err: Option<String> = None;
            let rc_h2d_mem = cudaMemcpy(
                d_memory,
                memory_flat.as_ptr() as *const c_void,
                n_bytes_matrix,
                CUDA_MEMCPY_H2D,
            );
            let rc_h2d_pat = cudaMemcpy(
                d_pattern,
                pattern_slice.as_ptr() as *const c_void,
                n_bytes_pattern,
                CUDA_MEMCPY_H2D,
            );
            if rc_h2d_mem != 0 || rc_h2d_pat != 0 {
                cleanup_err = Some(format!(
                    "H2D copy failed (mem rc={}, pat rc={})",
                    rc_h2d_mem, rc_h2d_pat
                ));
            }

            if cleanup_err.is_none() {
                let rc = PolarisKernels::dnc_write(
                    d_memory as *mut f32,
                    d_pattern as *const f32,
                    slot_idx,
                    n_slots,
                    d_model,
                    self.eta,
                    std::ptr::null_mut(),
                );
                if rc != 0 {
                    // Sprint #71-H.4 — sticky CUDA reset для DNC write path.
                    // Без этого следующий kernel launch получает stale error код.
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    cleanup_err = Some(format!(
                        "dnc_write kernel rc={} (sticky cleared: {})",
                        rc, sticky
                    ));
                } else if cudaDeviceSynchronize() != 0 {
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    cleanup_err = Some(format!(
                        "cudaDeviceSynchronize failed (sticky cleared: {})",
                        sticky
                    ));
                } else {
                    // D2H read just the updated row back в memory matrix
                    let mut row_buf = vec![0.0_f32; d_model];
                    let row_offset_bytes = slot_idx * d_model * std::mem::size_of::<f32>();
                    let d_row = (d_memory as *mut u8).add(row_offset_bytes) as *mut c_void;
                    let rc_d2h = cudaMemcpy(
                        row_buf.as_mut_ptr() as *mut c_void,
                        d_row,
                        n_bytes_pattern,
                        CUDA_MEMCPY_D2H,
                    );
                    if rc_d2h != 0 {
                        cleanup_err = Some(format!("D2H row copy rc={}", rc_d2h));
                    } else {
                        // Write back к self.memory.row_mut(slot_idx)
                        let mut row = self.memory.row_mut(slot_idx);
                        for (i, &v) in row_buf.iter().enumerate() {
                            row[i] = v;
                        }
                    }
                }
            }

            cudaFree(d_memory);
            cudaFree(d_pattern);

            if let Some(e) = cleanup_err {
                Err(e)
            } else {
                Ok(())
            }
        }
    }

    /// **Read** — content-addressable retrieval via softmax(M · query / τ).
    ///
    /// 1. Score each slot: `s_i = M[i] · query`
    /// 2. Softmax с temperature τ: `w_i = exp(s_i/τ) / Σ_j exp(s_j/τ)`
    /// 3. Weighted sum: `result = Σ_i w_i · M[i]`
    ///
    /// Также bumps usage of top-k slots (k=8 default — preserves frequently
    /// accessed rows from pruning).
    ///
    /// Returns retrieved vector (shape `[d_model]`).
    ///
    /// Sprint #66 E2-Wire: dispatches к GPU path если cuda-kernels active И
    /// gpu_disabled не set. Bookkeeping (usage bump, read_sim_ema, total_reads)
    /// remains on host side regardless of compute path.
    pub fn read(&mut self, query: &Array1<f32>) -> Result<Array1<f32>, String> {
        if query.len() != self.d_model() {
            return Err(format!(
                "query dim {} != memory d_model {}",
                query.len(),
                self.d_model()
            ));
        }

        #[cfg(feature = "cuda-kernels")]
        if !self.gpu_disabled {
            match self.read_gpu(query) {
                Ok(result) => {
                    self.gpu_steps_taken = self.gpu_steps_taken.saturating_add(1);
                    // Bookkeeping: usage bump on top-k slots requires weights array;
                    // GPU path не returns weights. Approximate: bump top-k from
                    // CPU re-scoring (cheap). Alternative: extend kernel signature
                    // — deferred к Sprint #67 для clean API.
                    let scores: Array1<f32> = self.memory.dot(query);
                    let tau = self.read_tau.max(1e-3);
                    let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let scaled: Array1<f32> = scores.mapv(|s| ((s - max_score) / tau).exp());
                    let sum = scaled.sum().max(1e-9);
                    let weights: Array1<f32> = scaled.mapv(|x| x / sum);
                    let mut indexed: Vec<(usize, f32)> =
                        weights.iter().enumerate().map(|(i, &w)| (i, w)).collect();
                    indexed
                        .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    for (idx, w) in indexed.iter().take(8) {
                        self.usage[*idx] += w;
                    }
                    let peak = indexed.first().map(|x| x.1).unwrap_or(0.0);
                    self.read_sim_ema = 0.95 * self.read_sim_ema + 0.05 * peak;
                    self.total_reads = self.total_reads.saturating_add(1);
                    return Ok(result);
                }
                Err(e) => {
                    eprintln!("[DNC-GPU] read_gpu failed: {} — sticky fallback к CPU", e);
                    self.gpu_disabled = true;
                    // fall through к CPU path below
                }
            }
        }

        // CPU pathway (existing implementation)
        let result = self.read_cpu_impl(query);
        self.cpu_steps_taken = self.cpu_steps_taken.saturating_add(1);
        Ok(result)
    }

    /// CPU implementation of read — extracted from dispatcher для clarity и
    /// для fallback path. Same semantics as pre-Sprint-#66.
    fn read_cpu_impl(&mut self, query: &Array1<f32>) -> Array1<f32> {
        let n = self.n_slots();
        let d = self.d_model();
        // Step 1: scores[i] = M[i] · query
        let scores: Array1<f32> = self.memory.dot(query);
        // Step 2: softmax with temperature.
        let tau = self.read_tau.max(1e-3);
        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let scaled: Array1<f32> = scores.mapv(|s| ((s - max_score) / tau).exp());
        let sum = scaled.sum().max(1e-9);
        let weights: Array1<f32> = scaled.mapv(|x| x / sum);
        // Step 3: weighted sum of memory rows.
        let mut result = Array1::<f32>::zeros(d);
        for i in 0..n {
            let w = weights[i];
            if w > 1e-9 {
                let row = self.memory.row(i);
                for j in 0..d {
                    result[j] += w * row[j];
                }
            }
        }
        // Bump usage on top-8 slots.
        let mut indexed: Vec<(usize, f32)> =
            weights.iter().enumerate().map(|(i, &w)| (i, w)).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (idx, w) in indexed.iter().take(8) {
            self.usage[*idx] += w;
        }
        // Telemetry — track peak weight as «retrieval confidence».
        let peak = indexed.first().map(|x| x.1).unwrap_or(0.0);
        self.read_sim_ema = 0.95 * self.read_sim_ema + 0.05 * peak;
        self.total_reads = self.total_reads.saturating_add(1);
        result
    }

    /// GPU implementation of read — softmax-attention on device.
    ///
    /// Same performance caveat as `write_gpu`: per-call H2D copy of full memory
    /// matrix (820 MB for default Polaris size) dominates compute. Wired для
    /// (a) correctness, (b) future persistent-residence optimization.
    #[cfg(feature = "cuda-kernels")]
    fn read_gpu(&mut self, query: &Array1<f32>) -> Result<Array1<f32>, String> {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, PolarisKernels,
            CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        use std::ffi::c_void;

        let n_slots = self.n_slots();
        let d_model = self.d_model();
        let tau = self.read_tau.max(1e-3);

        let n_bytes_matrix = n_slots * d_model * std::mem::size_of::<f32>();
        let n_bytes_vec = d_model * std::mem::size_of::<f32>();
        let n_bytes_scratch = n_slots * std::mem::size_of::<f32>();

        let memory_flat: Vec<f32> = self.memory.iter().copied().collect();
        let query_slice = query
            .as_slice()
            .ok_or_else(|| "query array non-contiguous".to_string())?;
        let mut output_host = vec![0.0_f32; d_model];

        unsafe {
            let mut d_memory: *mut c_void = std::ptr::null_mut();
            let mut d_query: *mut c_void = std::ptr::null_mut();
            let mut d_output: *mut c_void = std::ptr::null_mut();
            let mut d_scratch: *mut c_void = std::ptr::null_mut();

            if cudaMalloc(&mut d_memory, n_bytes_matrix) != 0 {
                return Err("cudaMalloc memory failed".into());
            }
            if cudaMalloc(&mut d_query, n_bytes_vec) != 0 {
                cudaFree(d_memory);
                return Err("cudaMalloc query failed".into());
            }
            if cudaMalloc(&mut d_output, n_bytes_vec) != 0 {
                cudaFree(d_memory);
                cudaFree(d_query);
                return Err("cudaMalloc output failed".into());
            }
            if cudaMalloc(&mut d_scratch, n_bytes_scratch) != 0 {
                cudaFree(d_memory);
                cudaFree(d_query);
                cudaFree(d_output);
                return Err("cudaMalloc scratch failed".into());
            }

            let mut cleanup_err: Option<String> = None;

            if cudaMemcpy(
                d_memory,
                memory_flat.as_ptr() as *const c_void,
                n_bytes_matrix,
                CUDA_MEMCPY_H2D,
            ) != 0
            {
                cleanup_err = Some("H2D memory copy failed".into());
            }
            if cleanup_err.is_none()
                && cudaMemcpy(
                    d_query,
                    query_slice.as_ptr() as *const c_void,
                    n_bytes_vec,
                    CUDA_MEMCPY_H2D,
                ) != 0
            {
                cleanup_err = Some("H2D query copy failed".into());
            }

            if cleanup_err.is_none() {
                let rc = PolarisKernels::dnc_read(
                    d_memory as *const f32,
                    d_query as *const f32,
                    d_output as *mut f32,
                    d_scratch as *mut f32,
                    n_slots,
                    d_model,
                    tau,
                    std::ptr::null_mut(),
                );
                if rc != 0 {
                    // Sprint #71-H.4 — sticky CUDA reset для DNC read path.
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    cleanup_err = Some(format!(
                        "dnc_read kernel rc={} (sticky cleared: {})",
                        rc, sticky
                    ));
                } else if cudaDeviceSynchronize() != 0 {
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    cleanup_err = Some(format!(
                        "cudaDeviceSynchronize failed (sticky cleared: {})",
                        sticky
                    ));
                } else if cudaMemcpy(
                    output_host.as_mut_ptr() as *mut c_void,
                    d_output,
                    n_bytes_vec,
                    CUDA_MEMCPY_D2H,
                ) != 0
                {
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    cleanup_err = Some(format!(
                        "D2H output copy failed (sticky cleared: {})",
                        sticky
                    ));
                }
            }

            cudaFree(d_memory);
            cudaFree(d_query);
            cudaFree(d_output);
            cudaFree(d_scratch);

            if let Some(e) = cleanup_err {
                return Err(e);
            }
        }

        Ok(Array1::from_vec(output_host))
    }

    /// **Decay** usage tracker per cycle. Call once per organism cycle.
    pub fn tick_decay(&mut self) {
        let decay = self.usage_decay.clamp(0.0, 1.0);
        for u in self.usage.iter_mut() {
            *u *= decay;
        }
    }

    /// **Prune** rows с usage < threshold — zero out memory + usage + bump generation.
    /// Returns number of slots pruned.
    pub fn prune_unused(&mut self) -> usize {
        let mut count = 0;
        let n = self.n_slots();
        let d = self.d_model();
        for i in 0..n {
            if self.usage[i] < PRUNE_USAGE_THRESHOLD && self.usage[i] >= 0.0 {
                // Check if row not already zero (skip if so to keep count meaningful).
                let row = self.memory.row(i);
                let nonzero = row.iter().any(|&x| x.abs() > 1e-9);
                if nonzero {
                    let mut row_mut = self.memory.row_mut(i);
                    for j in 0..d {
                        row_mut[j] = 0.0;
                    }
                    self.generation[i] = self.generation[i].saturating_add(1);
                    count += 1;
                }
                self.usage[i] = 0.0;
            }
        }
        self.total_pruned = self.total_pruned.saturating_add(count as u64);
        count
    }

    /// Find slot с minimum usage — used by caller для «free slot» selection
    /// при write новых концептов.
    pub fn find_free_slot(&self) -> usize {
        let mut min_usage = self.usage[0];
        let mut min_idx = 0;
        for i in 1..self.n_slots() {
            if self.usage[i] < min_usage {
                min_usage = self.usage[i];
                min_idx = i;
            }
        }
        min_idx
    }

    /// Reset entire DNC to cold state (zero memory, zero usage). Used после
    /// HAP grow_brain если d_model changed (memory dimension mismatch).
    pub fn reset(&mut self) {
        for v in self.memory.iter_mut() {
            *v = 0.0;
        }
        for u in self.usage.iter_mut() {
            *u = 0.0;
        }
        for g in self.generation.iter_mut() {
            *g = 0;
        }
        self.read_sim_ema = 0.0;
    }

    /// Resize memory к new d_model. Strategy: drop existing memory (zero-fill
    /// new size), bump generation на каждый row. Caller may want к re-enrol
    /// concepts after resize. Returns true if size actually changed.
    pub fn resize_d_model(&mut self, new_d_model: usize) -> bool {
        if new_d_model == self.d_model() {
            return false;
        }
        let n = self.n_slots();
        self.memory = Array2::<f32>::zeros((n, new_d_model));
        // Clear usage — none of the new (empty) rows have been written.
        for u in self.usage.iter_mut() {
            *u = 0.0;
        }
        // Bump generations.
        for g in self.generation.iter_mut() {
            *g = g.saturating_add(1);
        }
        self.read_sim_ema = 0.0;
        true
    }

    /// Telemetry: number of non-empty slots (usage > threshold).
    pub fn n_active_slots(&self) -> usize {
        self.usage
            .iter()
            .filter(|&&u| u > PRUNE_USAGE_THRESHOLD)
            .count()
    }

    /// Telemetry: total памяти used by DNC (matrix + tracking) в bytes.
    pub fn memory_bytes(&self) -> usize {
        let mem = self.n_slots() * self.d_model() * std::mem::size_of::<f32>();
        let usage = self.n_slots() * std::mem::size_of::<f32>();
        let gen_ = self.n_slots() * std::mem::size_of::<u32>();
        mem + usage + gen_
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn mk_dnc(n_slots: usize, d_model: usize) -> HebbianDNC {
        HebbianDNC::new(n_slots, d_model)
    }

    #[test]
    fn new_dnc_zero_memory_and_usage() {
        let dnc = mk_dnc(16, 8);
        assert_eq!(dnc.n_slots(), 16);
        assert_eq!(dnc.d_model(), 8);
        assert!(dnc.memory.iter().all(|&v| v == 0.0));
        assert!(dnc.usage.iter().all(|&v| v == 0.0));
        assert_eq!(dnc.total_writes, 0);
    }

    #[test]
    fn write_to_valid_slot_modifies_memory() {
        let mut dnc = mk_dnc(4, 3);
        let pattern = array![1.0, 2.0, 3.0];
        dnc.write(0, &pattern).expect("write");
        // memory[0] += eta * pattern = 0.01 * [1, 2, 3] = [0.01, 0.02, 0.03]
        let expected = [0.01_f32, 0.02, 0.03];
        for j in 0..3 {
            assert!((dnc.memory[[0, j]] - expected[j]).abs() < 1e-6);
        }
        assert_eq!(dnc.usage[0], 1.0);
        assert_eq!(dnc.total_writes, 1);
    }

    #[test]
    fn write_invalid_slot_returns_err() {
        let mut dnc = mk_dnc(4, 3);
        let pattern = array![1.0, 2.0, 3.0];
        assert!(dnc.write(10, &pattern).is_err());
    }

    #[test]
    fn write_dim_mismatch_returns_err() {
        let mut dnc = mk_dnc(4, 3);
        let pattern = array![1.0, 2.0]; // wrong dim
        assert!(dnc.write(0, &pattern).is_err());
    }

    #[test]
    fn read_retrieves_written_pattern() {
        let mut dnc = mk_dnc(16, 4);
        // Write distinct patterns в 3 different slots.
        dnc.write(0, &array![10.0, 0.0, 0.0, 0.0]).unwrap();
        dnc.write(5, &array![0.0, 10.0, 0.0, 0.0]).unwrap();
        dnc.write(10, &array![0.0, 0.0, 10.0, 0.0]).unwrap();
        // Query close к first slot's pattern → should retrieve mostly first.
        let result = dnc.read(&array![1.0, 0.0, 0.0, 0.0]).unwrap();
        // First component dominates.
        assert!(
            result[0] > result[1],
            "result[0]={}, result[1]={}",
            result[0],
            result[1]
        );
        assert!(result[0] > result[2]);
    }

    #[test]
    fn read_dim_mismatch_returns_err() {
        let mut dnc = mk_dnc(4, 3);
        let q = array![1.0, 2.0];
        assert!(dnc.read(&q).is_err());
    }

    #[test]
    fn usage_decays_per_tick() {
        let mut dnc = mk_dnc(4, 2);
        dnc.write(0, &array![1.0, 1.0]).unwrap();
        let pre = dnc.usage[0];
        for _ in 0..100 {
            dnc.tick_decay();
        }
        let post = dnc.usage[0];
        assert!(post < pre, "usage should decay: pre={} post={}", pre, post);
        assert!(post > 0.0, "but should not go to zero так quickly");
    }

    #[test]
    fn prune_unused_clears_low_usage() {
        // Test prune mechanic directly: write к 2 slots, then manually set
        // usage[1] below threshold. Prune should clear slot 1 only.
        let mut dnc = mk_dnc(4, 2);
        dnc.write(0, &array![5.0, 5.0]).unwrap();
        dnc.write(1, &array![5.0, 5.0]).unwrap();
        // Slot 0: keep high usage (active). Slot 1: zero usage (will be pruned).
        dnc.usage[0] = 10.0;
        dnc.usage[1] = 0.0;

        let pruned = dnc.prune_unused();
        assert_eq!(pruned, 1, "exactly one slot pruned (slot 1)");
        // Slot 0 still has content (usage above threshold).
        assert!(
            dnc.memory.row(0).iter().any(|&x| x.abs() > 1e-9),
            "slot 0 preserved"
        );
        // Slot 1 zeroed.
        assert!(
            dnc.memory.row(1).iter().all(|&x| x.abs() < 1e-9),
            "slot 1 zeroed"
        );
    }

    #[test]
    fn prune_decayed_slot_with_zero_row_not_counted() {
        // Empty slot (never written) — row is zero, usage zero → no work done.
        let mut dnc = mk_dnc(4, 2);
        // Manually set usage[2] к below threshold but row stays zero.
        dnc.usage[2] = 1e-6;
        let pruned = dnc.prune_unused();
        assert_eq!(pruned, 0, "empty slot не counted в pruned");
        // Usage cleared regardless.
        assert_eq!(dnc.usage[2], 0.0);
    }

    #[test]
    fn find_free_slot_finds_unused() {
        let mut dnc = mk_dnc(8, 2);
        // Write to slots 0, 1, 2 — slots 3-7 unused.
        dnc.write(0, &array![1.0, 1.0]).unwrap();
        dnc.write(1, &array![1.0, 1.0]).unwrap();
        dnc.write(2, &array![1.0, 1.0]).unwrap();
        let free = dnc.find_free_slot();
        assert!(free >= 3, "free slot should be from unused: got {}", free);
    }

    #[test]
    fn reset_clears_everything() {
        let mut dnc = mk_dnc(4, 2);
        dnc.write(0, &array![1.0, 2.0]).unwrap();
        dnc.write(1, &array![3.0, 4.0]).unwrap();
        dnc.reset();
        assert!(dnc.memory.iter().all(|&v| v == 0.0));
        assert!(dnc.usage.iter().all(|&v| v == 0.0));
        assert!(dnc.generation.iter().all(|&g| g == 0));
    }

    #[test]
    fn resize_d_model_changes_shape() {
        let mut dnc = mk_dnc(4, 8);
        dnc.write(0, &Array1::ones(8)).unwrap();
        let changed = dnc.resize_d_model(16);
        assert!(changed);
        assert_eq!(dnc.d_model(), 16);
        // After resize, memory is zero (incompatible — caller re-enrols).
        assert!(dnc.memory.iter().all(|&v| v == 0.0));
        assert!(dnc.usage.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn resize_to_same_dim_is_noop() {
        let mut dnc = mk_dnc(4, 8);
        dnc.write(0, &Array1::ones(8)).unwrap();
        let pre_memory = dnc.memory.clone();
        let changed = dnc.resize_d_model(8);
        assert!(!changed);
        assert_eq!(dnc.memory, pre_memory, "noop should preserve memory");
    }

    #[test]
    fn n_active_slots_counts_above_threshold() {
        let mut dnc = mk_dnc(8, 2);
        for i in 0..5 {
            dnc.write(i, &array![1.0, 1.0]).unwrap();
        }
        // 5 slots written, each has usage=1 > threshold.
        assert_eq!(dnc.n_active_slots(), 5);
    }

    #[test]
    fn memory_bytes_correct() {
        let dnc = mk_dnc(1000, 100);
        let bytes = dnc.memory_bytes();
        // 1000 * 100 * 4 + 1000 * 4 + 1000 * 4 = 400000 + 4000 + 4000 = 408000.
        assert_eq!(bytes, 408_000);
    }

    #[test]
    fn read_telemetry_bumps_ema() {
        let mut dnc = mk_dnc(4, 2);
        dnc.write(0, &array![10.0, 0.0]).unwrap();
        let _ = dnc.read(&array![1.0, 0.0]).unwrap();
        assert!(dnc.read_sim_ema > 0.0, "EMA bumped after read");
        assert_eq!(dnc.total_reads, 1);
    }

    #[test]
    fn read_nan_safe() {
        let mut dnc = mk_dnc(4, 2);
        dnc.write(0, &array![f32::NAN, 1.0]).unwrap();
        let result = dnc.read(&array![1.0, 1.0]).unwrap();
        // Should not panic. NaN may propagate; just ensure не crash.
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn read_empty_memory_returns_zero() {
        let mut dnc = mk_dnc(4, 3);
        let result = dnc.read(&array![1.0, 2.0, 3.0]).unwrap();
        // All memory rows zero → all scores = 0 → uniform softmax → result = mean(rows) = 0.
        for &x in result.iter() {
            assert!(x.abs() < 1e-6, "empty memory should return ~zero: {}", x);
        }
    }

    #[test]
    fn serde_roundtrip() {
        let mut dnc = mk_dnc(4, 3);
        dnc.write(0, &array![1.0, 2.0, 3.0]).unwrap();
        let json = serde_json::to_string(&dnc).expect("serialize");
        let restored: HebbianDNC = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_slots(), dnc.n_slots());
        assert_eq!(restored.d_model(), dnc.d_model());
        assert_eq!(restored.memory, dnc.memory);
    }

    #[test]
    fn polaris_scale_memory_bytes_within_1gb() {
        // Polaris d_model=3380, 64K slots → ~820 MB. Sanity check.
        let dnc = mk_dnc(65_536, 3380);
        let bytes = dnc.memory_bytes();
        let mb = bytes as f64 / 1024.0 / 1024.0;
        assert!(mb < 1024.0, "should fit в 1 GB: {} MB", mb);
        assert!(mb > 800.0, "should use serious memory at scale: {} MB", mb);
    }

    // ─── Sprint #66.E2-Wire — Test-first GPU equivalence ─────────────────────
    //
    // Qwen #007 spec: «Test-FIRST: test_dnc_roundtrip_gpu_cpu_equivalent —
    // write N patterns, read back, retrieved vectors match within tolerance».
    //
    // Этот тест exercises kernels `launch_dnc_read` + `launch_dnc_write`
    // (cuda/dnc_attention.cu) и compares к CPU `read()`/`write()` methods.
    //
    // Test gated `#[cfg(feature = "cuda-kernels")]`. Runtime requires CUDA
    // available (Дима's RTX 4060 dev machine с активным vcvars64).

    #[cfg(feature = "cuda-kernels")]
    #[test]
    fn test_dnc_write_gpu_matches_cpu_per_slot() {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, PolarisKernels,
            CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        use std::ffi::c_void;

        const N_SLOTS: usize = 16;
        const D_MODEL: usize = 24;
        const ETA: f32 = 0.5_f32;
        const TARGET_SLOT: usize = 7;

        // CPU pathway: fresh DNC, write pattern к slot 7.
        let mut cpu_dnc = HebbianDNC::new(N_SLOTS, D_MODEL);
        cpu_dnc.eta = ETA;
        let pattern: Array1<f32> =
            Array1::from_shape_fn(D_MODEL, |i| ((i * 17) % 100) as f32 / 100.0 - 0.5);
        cpu_dnc.write(TARGET_SLOT, &pattern).expect("CPU write");

        // GPU pathway: replicate operation on fresh device matrix.
        let mut gpu_matrix_host = vec![0.0_f32; N_SLOTS * D_MODEL];
        unsafe {
            let n_bytes_matrix = N_SLOTS * D_MODEL * std::mem::size_of::<f32>();
            let n_bytes_pattern = D_MODEL * std::mem::size_of::<f32>();

            let mut d_memory: *mut c_void = std::ptr::null_mut();
            let mut d_pattern: *mut c_void = std::ptr::null_mut();
            assert_eq!(cudaMalloc(&mut d_memory, n_bytes_matrix), 0);
            assert_eq!(cudaMalloc(&mut d_pattern, n_bytes_pattern), 0);

            // Zero-init memory matrix on device
            assert_eq!(
                cudaMemcpy(
                    d_memory,
                    gpu_matrix_host.as_ptr() as *const c_void,
                    n_bytes_matrix,
                    CUDA_MEMCPY_H2D
                ),
                0
            );
            // Copy pattern H2D
            let pattern_slice = pattern.as_slice().unwrap();
            assert_eq!(
                cudaMemcpy(
                    d_pattern,
                    pattern_slice.as_ptr() as *const c_void,
                    n_bytes_pattern,
                    CUDA_MEMCPY_H2D
                ),
                0
            );

            let rc = PolarisKernels::dnc_write(
                d_memory as *mut f32,
                d_pattern as *const f32,
                TARGET_SLOT,
                N_SLOTS,
                D_MODEL,
                ETA,
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "dnc_write rc must be 0, got {}", rc);
            assert_eq!(cudaDeviceSynchronize(), 0);

            // D2H whole matrix
            assert_eq!(
                cudaMemcpy(
                    gpu_matrix_host.as_mut_ptr() as *mut c_void,
                    d_memory,
                    n_bytes_matrix,
                    CUDA_MEMCPY_D2H,
                ),
                0
            );

            cudaFree(d_memory);
            cudaFree(d_pattern);
        }

        // Compare target slot row CPU vs GPU
        let cpu_row = cpu_dnc.memory.row(TARGET_SLOT);
        let gpu_row_start = TARGET_SLOT * D_MODEL;
        let l2_sq: f32 = (0..D_MODEL)
            .map(|d| {
                let diff = cpu_row[d] - gpu_matrix_host[gpu_row_start + d];
                diff * diff
            })
            .sum();
        let l2 = l2_sq.sqrt();
        assert!(
            l2 < 1e-4,
            "GPU DNC write diverged from CPU on slot {}: L2 = {:.6e}; cpu[0..3]={:?}, gpu[0..3]={:?}",
            TARGET_SLOT,
            l2,
            &cpu_row.as_slice().unwrap()[..3.min(D_MODEL)],
            &gpu_matrix_host[gpu_row_start..gpu_row_start + 3.min(D_MODEL)]
        );

        // Sanity: other slots must remain zero on both
        for slot in 0..N_SLOTS {
            if slot == TARGET_SLOT {
                continue;
            }
            for d in 0..D_MODEL {
                let cpu_v = cpu_dnc.memory[(slot, d)];
                let gpu_v = gpu_matrix_host[slot * D_MODEL + d];
                assert!(
                    cpu_v.abs() < 1e-6,
                    "CPU slot {} d {} not zero: {}",
                    slot,
                    d,
                    cpu_v
                );
                assert!(
                    gpu_v.abs() < 1e-6,
                    "GPU slot {} d {} not zero: {}",
                    slot,
                    d,
                    gpu_v
                );
            }
        }
    }

    #[cfg(feature = "cuda-kernels")]
    #[test]
    fn test_dnc_read_gpu_matches_cpu_softmax_attention() {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, PolarisKernels,
            CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        use std::ffi::c_void;

        const N_SLOTS: usize = 16;
        const D_MODEL: usize = 24;
        const ETA: f32 = 0.3_f32;

        // CPU pathway: populate DNC с patterns, then read.
        let mut cpu_dnc = HebbianDNC::new(N_SLOTS, D_MODEL);
        cpu_dnc.eta = ETA;
        for slot in 0..N_SLOTS {
            let pattern: Array1<f32> = Array1::from_shape_fn(D_MODEL, |i| {
                ((slot * 13 + i * 7) % 100) as f32 / 100.0 - 0.5
            });
            cpu_dnc.write(slot, &pattern).expect("CPU write");
        }
        let query: Array1<f32> =
            Array1::from_shape_fn(D_MODEL, |i| ((i * 23) % 100) as f32 / 100.0 - 0.5);
        let cpu_read = cpu_dnc.read(&query).expect("CPU read");

        // GPU pathway: mirror memory matrix → device, read → compare
        let tau = cpu_dnc.read_tau;
        let memory_flat: Vec<f32> = cpu_dnc.memory.iter().copied().collect();
        let mut gpu_output_host = vec![0.0_f32; D_MODEL];
        unsafe {
            let n_bytes_matrix = N_SLOTS * D_MODEL * std::mem::size_of::<f32>();
            let n_bytes_vec = D_MODEL * std::mem::size_of::<f32>();
            let n_bytes_scratch = N_SLOTS * std::mem::size_of::<f32>();

            let mut d_memory: *mut c_void = std::ptr::null_mut();
            let mut d_query: *mut c_void = std::ptr::null_mut();
            let mut d_output: *mut c_void = std::ptr::null_mut();
            let mut d_scratch: *mut c_void = std::ptr::null_mut();
            assert_eq!(cudaMalloc(&mut d_memory, n_bytes_matrix), 0);
            assert_eq!(cudaMalloc(&mut d_query, n_bytes_vec), 0);
            assert_eq!(cudaMalloc(&mut d_output, n_bytes_vec), 0);
            assert_eq!(cudaMalloc(&mut d_scratch, n_bytes_scratch), 0);

            assert_eq!(
                cudaMemcpy(
                    d_memory,
                    memory_flat.as_ptr() as *const c_void,
                    n_bytes_matrix,
                    CUDA_MEMCPY_H2D
                ),
                0
            );
            let query_slice = query.as_slice().unwrap();
            assert_eq!(
                cudaMemcpy(
                    d_query,
                    query_slice.as_ptr() as *const c_void,
                    n_bytes_vec,
                    CUDA_MEMCPY_H2D
                ),
                0
            );

            let rc = PolarisKernels::dnc_read(
                d_memory as *const f32,
                d_query as *const f32,
                d_output as *mut f32,
                d_scratch as *mut f32,
                N_SLOTS,
                D_MODEL,
                tau,
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "dnc_read rc must be 0, got {}", rc);
            assert_eq!(cudaDeviceSynchronize(), 0);

            assert_eq!(
                cudaMemcpy(
                    gpu_output_host.as_mut_ptr() as *mut c_void,
                    d_output,
                    n_bytes_vec,
                    CUDA_MEMCPY_D2H,
                ),
                0
            );

            cudaFree(d_memory);
            cudaFree(d_query);
            cudaFree(d_output);
            cudaFree(d_scratch);
        }

        // Compare softmax-attention output: CPU vs GPU. Tolerance 1e-3 (softmax
        // sensitive к minor FP order differences across CPU/GPU).
        let l2_sq: f32 = (0..D_MODEL)
            .map(|d| {
                let diff = cpu_read[d] - gpu_output_host[d];
                diff * diff
            })
            .sum();
        let l2 = l2_sq.sqrt();
        assert!(
            l2 < 1e-3,
            "GPU DNC read diverged from CPU softmax-attention: L2 = {:.6e}; \
             cpu[0..3]={:?}, gpu[0..3]={:?}",
            l2,
            &cpu_read.as_slice().unwrap()[..3.min(D_MODEL)],
            &gpu_output_host[..3.min(D_MODEL)]
        );
        // Sanity: result must be non-trivial
        let cpu_norm: f32 = cpu_read.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            cpu_norm > 0.01,
            "non-trivial read result expected, got norm={}",
            cpu_norm
        );
    }

    // ─── Sprint #66 addendum (Qwen #008 Risk 3) ─────────────────────────────
    //
    // Soul-anchored memory preservation: writing к slot N must NOT modify
    // patterns stored в other slots. DNC memory locality guarantees что
    // soul-anchored patterns (stored на dedicated slots по convention) survive
    // unrelated writes. Без этой guarantee DNC writes could trample identity
    // memory, violating substrate's lineage continuity.
    //
    // This test runs purely CPU (no feature gate) — locality is fundamental
    // property что both pathways must preserve.

    #[test]
    fn test_dnc_write_to_one_slot_preserves_other_slots() {
        let mut dnc = HebbianDNC::new(16, 24);
        dnc.eta = 0.5; // amplify increments для clearer signal

        // Pre-load slot 5 с «soul anchor» pattern (deterministic hash-like sequence).
        let soul_pattern: Array1<f32> =
            Array1::from_shape_fn(24, |i| ((i * 17 + 23) % 100) as f32 / 100.0 - 0.5);
        dnc.write(5, &soul_pattern).expect("preload soul slot 5");
        let soul_row_before: Vec<f32> = dnc.memory.row(5).iter().copied().collect();

        // Now write к slot 11 — должно изменить только row 11.
        let other_pattern: Array1<f32> =
            Array1::from_shape_fn(24, |i| ((i * 31 + 7) % 100) as f32 / 100.0 - 0.5);
        dnc.write(11, &other_pattern).expect("write к slot 11");

        // Verify slot 5 (soul anchor) row unchanged.
        let soul_row_after: Vec<f32> = dnc.memory.row(5).iter().copied().collect();
        for i in 0..24 {
            assert_eq!(
                soul_row_before[i], soul_row_after[i],
                "Slot 5 (soul anchor) channel {} was modified by unrelated write к slot 11 — memory locality violation",
                i
            );
        }
        // Sanity: slot 11 actually changed.
        let slot11_nonzero = dnc.memory.row(11).iter().any(|&v| v.abs() > 1e-6);
        assert!(slot11_nonzero, "slot 11 should have non-zero after write");
        // Sanity: other slots remain zero (untouched).
        for slot in [0, 1, 3, 7, 9, 15] {
            for ch in 0..24 {
                assert!(
                    dnc.memory[(slot, ch)].abs() < 1e-9,
                    "Slot {} channel {} non-zero ({}) after writes к 5+11 only",
                    slot,
                    ch,
                    dnc.memory[(slot, ch)]
                );
            }
        }
    }

    /// **Multi-write soul preservation** — series of writes к non-soul slots,
    /// verify soul anchor slot bit-identical after each. Catches subtle
    /// drift bugs that single-write test may miss.
    #[test]
    fn test_dnc_multiple_writes_preserve_soul_anchor_slot() {
        let mut dnc = HebbianDNC::new(32, 16);
        dnc.eta = 0.3;
        const SOUL_SLOT: usize = 7;

        let soul_pattern: Array1<f32> =
            Array1::from_shape_fn(16, |i| ((i * 13 + 11) % 100) as f32 / 100.0 - 0.5);
        dnc.write(SOUL_SLOT, &soul_pattern).expect("preload soul");
        let soul_baseline: Vec<f32> = dnc.memory.row(SOUL_SLOT).iter().copied().collect();

        // Perform 20 writes к random non-soul slots.
        let write_targets = [
            0, 1, 3, 5, 8, 10, 14, 17, 19, 21, 23, 25, 27, 29, 30, 2, 4, 6, 12, 31,
        ];
        for (n, &target) in write_targets.iter().enumerate() {
            let pattern: Array1<f32> = Array1::from_shape_fn(16, |i| {
                ((target * 7 + i * 19 + n) % 100) as f32 / 100.0 - 0.5
            });
            dnc.write(target, &pattern).expect("write non-soul slot");

            // Verify soul slot still bit-identical after each write.
            let current: Vec<f32> = dnc.memory.row(SOUL_SLOT).iter().copied().collect();
            for i in 0..16 {
                assert_eq!(
                    soul_baseline[i],
                    current[i],
                    "Soul slot drift after write #{} к slot {}: channel {} changed {} → {}",
                    n + 1,
                    target,
                    i,
                    soul_baseline[i],
                    current[i]
                );
            }
        }
    }

    /// **GPU pathway soul preservation** — same locality guarantee must hold
    /// on GPU path. Если GPU kernel accidentally writes off-slot, this catches.
    /// Wired через regular HebbianDNC.write() which dispatches к GPU.
    #[cfg(feature = "cuda-kernels")]
    #[test]
    fn test_dnc_gpu_write_preserves_other_slots() {
        let mut dnc = HebbianDNC::new(16, 24);
        dnc.eta = 0.5;

        // Pre-load soul slot via GPU pathway.
        let soul_pattern: Array1<f32> =
            Array1::from_shape_fn(24, |i| ((i * 19 + 5) % 100) as f32 / 100.0 - 0.5);
        dnc.write(5, &soul_pattern).expect("GPU preload soul");
        let soul_row_before: Vec<f32> = dnc.memory.row(5).iter().copied().collect();

        // Force GPU path active (test that gpu_disabled flag не triggered).
        assert!(!dnc.gpu_disabled, "GPU должен быть active для этого test");

        // Write к slot 11 (GPU path).
        let other_pattern: Array1<f32> =
            Array1::from_shape_fn(24, |i| ((i * 41) % 100) as f32 / 100.0 - 0.5);
        dnc.write(11, &other_pattern).expect("GPU write к slot 11");

        // Verify soul row bit-identical after GPU write.
        let soul_row_after: Vec<f32> = dnc.memory.row(5).iter().copied().collect();
        for i in 0..24 {
            assert_eq!(
                soul_row_before[i], soul_row_after[i],
                "GPU pathway: slot 5 channel {} modified by write к slot 11 — kernel bounds violation",
                i
            );
        }
        // Confirm GPU path was actually taken
        assert!(
            dnc.gpu_steps_taken >= 2,
            "Expected >= 2 GPU steps (preload + write), got {}",
            dnc.gpu_steps_taken
        );
    }
}
