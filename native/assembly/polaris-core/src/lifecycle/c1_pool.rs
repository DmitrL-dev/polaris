//! Config-wired C1 pool observation candidate; graph and runtime unverified.
//! Requires the exact two reviewed dependency overlays and a new build fingerprint.
//! A validated observation is data, not a capability or a source-start permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1PoolFault {
    CallerIsRayonWorker,
    MissingRayonRegistry,
    RayonThreadCount,
    MatrixFeatureMismatch,
    MissingMatrixRegistry,
    MatrixThreadCount,
    MatrixTreeParallel,
}

pub(crate) fn check_existing_pools() -> Result<(), C1PoolFault> {
    validate(rayon_core::c1_pool_snapshot(), matrixmultiply::c1_pool_snapshot())
}

fn validate(rayon: rayon_core::C1PoolSnapshot, matrix: matrixmultiply::C1PoolSnapshot)
    -> Result<(), C1PoolFault>
{
    if rayon.caller_is_worker { return Err(C1PoolFault::CallerIsRayonWorker); }
    match rayon.global_threads {
        None => return Err(C1PoolFault::MissingRayonRegistry),
        Some(1) => {},
        Some(_) => return Err(C1PoolFault::RayonThreadCount),
    }
    if !matrix.threading_enabled { return Err(C1PoolFault::MatrixFeatureMismatch); }
    let registry = matrix.registry.ok_or(C1PoolFault::MissingMatrixRegistry)?;
    if registry.configured_threads != 1 { return Err(C1PoolFault::MatrixThreadCount); }
    if registry.tree_is_parallel { return Err(C1PoolFault::MatrixTreeParallel); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rayon() -> rayon_core::C1PoolSnapshot {
        rayon_core::C1PoolSnapshot { global_threads: Some(1), caller_is_worker: false }
    }
    fn matrix() -> matrixmultiply::C1PoolSnapshot {
        matrixmultiply::C1PoolSnapshot { threading_enabled: true,
            registry: Some(matrixmultiply::C1RegistrySnapshot {
                configured_threads: 1, tree_is_parallel: false,
            }) }
    }
    #[test]
    fn accepts_existing_single_thread_registries() { assert_eq!(validate(rayon(), matrix()), Ok(())); }
    #[test]
    fn rejects_missing_or_multithread_rayon() {
        for (global_threads, fault) in [(None, C1PoolFault::MissingRayonRegistry),
            (Some(0), C1PoolFault::RayonThreadCount), (Some(2), C1PoolFault::RayonThreadCount)] {
            assert_eq!(validate(rayon_core::C1PoolSnapshot { global_threads, ..rayon() }, matrix()), Err(fault));
        }
    }
    #[test]
    fn rejects_worker_even_when_both_pools_have_one_thread() {
        assert_eq!(validate(rayon_core::C1PoolSnapshot { caller_is_worker: true, ..rayon() }, matrix()),
                   Err(C1PoolFault::CallerIsRayonWorker));
    }
    #[test]
    fn rejects_absent_registry_or_disabled_matrix_threading() {
        assert_eq!(validate(rayon(), matrixmultiply::C1PoolSnapshot { registry: None, ..matrix() }),
                   Err(C1PoolFault::MissingMatrixRegistry));
        assert_eq!(validate(rayon(), matrixmultiply::C1PoolSnapshot { threading_enabled: false, ..matrix() }),
                   Err(C1PoolFault::MatrixFeatureMismatch));
    }
    #[test]
    fn rejects_cached_count_and_tree_shape_disagreement() {
        for (configured_threads, tree_is_parallel, fault) in [
            (2, false, C1PoolFault::MatrixThreadCount), (1, true, C1PoolFault::MatrixTreeParallel)] {
            assert_eq!(validate(rayon(), matrixmultiply::C1PoolSnapshot { threading_enabled: true,
                registry: Some(matrixmultiply::C1RegistrySnapshot { configured_threads, tree_is_parallel }) }),
                Err(fault));
        }
    }
}
