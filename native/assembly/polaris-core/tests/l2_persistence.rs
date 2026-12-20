//! Sprint #12.1 (Dr. Ada-Tuning) — L2 persistence policy test.
//!
//! Validates that:
//!   1. Device attribute queries return positive byte counts на CC 8.9
//!   2. Set / reset cycle succeeds для a region matching substrate's
//!      typical w_recurrent size (40 MB BF16 / 81 MB FP32)
//!   3. Recommended hit_ratio falls in [0, 1]
//!
//! Run locally:
//!
//! ```bash
//! cargo test --features "gpu cuda-kernels l2_persistence" --release \
//!     --test l2_persistence -- --ignored
//! ```

#![allow(unused_imports)]
#![allow(dead_code)]

#[cfg(feature = "l2_persistence")]
mod cpu_smoke {
    use polaris_core::cuda_arsenal::l2_persistence::{L2Error, L2Persistence};
    use std::ptr;

    #[test]
    fn set_persistent_rejects_null_ptr() {
        unsafe {
            let r = L2Persistence::set_persistent(ptr::null_mut(), 4096, 0.5, ptr::null_mut());
            assert!(matches!(
                r,
                Err(L2Error::InvalidArgs) | Err(L2Error::NotSupported)
            ));
        }
    }

    #[test]
    fn set_persistent_rejects_zero_size() {
        let bogus = 0x1000_usize as *mut std::ffi::c_void;
        unsafe {
            let r = L2Persistence::set_persistent(bogus, 0, 0.5, ptr::null_mut());
            assert!(matches!(
                r,
                Err(L2Error::InvalidArgs) | Err(L2Error::NotSupported)
            ));
        }
    }

    #[test]
    fn set_persistent_rejects_out_of_range_ratio() {
        let bogus = 0x1000_usize as *mut std::ffi::c_void;
        unsafe {
            let r = L2Persistence::set_persistent(bogus, 4096, -0.1, ptr::null_mut());
            assert!(matches!(
                r,
                Err(L2Error::InvalidArgs) | Err(L2Error::NotSupported)
            ));
            let r = L2Persistence::set_persistent(bogus, 4096, 1.5, ptr::null_mut());
            assert!(matches!(
                r,
                Err(L2Error::InvalidArgs) | Err(L2Error::NotSupported)
            ));
            let r = L2Persistence::set_persistent(bogus, 4096, f32::NAN, ptr::null_mut());
            assert!(matches!(
                r,
                Err(L2Error::InvalidArgs) | Err(L2Error::NotSupported)
            ));
        }
    }
}

#[cfg(all(feature = "gpu", feature = "cuda-kernels", feature = "l2_persistence"))]
mod gpu_correctness {
    use polaris_core::cuda_arsenal::l2_persistence::L2Persistence;
    use polaris_core::cuda_bridge::cuda_ffi::{cudaFree, cudaMalloc};
    use std::ffi::c_void;
    use std::ptr;

    /// Verify device attribute queries return positive byte counts.
    #[test]
    #[ignore = "requires GPU"]
    fn device_attributes_positive() {
        let max_window =
            L2Persistence::max_window_bytes(0).expect("max_window_bytes should succeed on Ada GPU");
        let l2_total =
            L2Persistence::cache_size_bytes(0).expect("cache_size_bytes should succeed on Ada GPU");
        let persisting_max = L2Persistence::persisting_max_bytes(0)
            .expect("persisting_max_bytes should succeed on Ada GPU");

        println!(
            "[l2] max_window={} MB  l2_total={} MB  persisting_max={} MB",
            max_window / (1024 * 1024),
            l2_total / (1024 * 1024),
            persisting_max / (1024 * 1024)
        );

        assert!(max_window > 0);
        assert!(l2_total > 0);
        assert!(persisting_max > 0);
        assert!(
            persisting_max <= l2_total,
            "persisting_max ({}) must be <= L2 total ({})",
            persisting_max,
            l2_total
        );
    }

    /// Verify recommended_hit_ratio sanity for substrate's typical weight size.
    #[test]
    #[ignore = "requires GPU"]
    fn recommended_hit_ratio_in_range() {
        // Substrate's w_recurrent FP32 at d=4506
        let w_size = 4506usize * 4506usize * 4;
        let ratio = L2Persistence::recommended_hit_ratio(w_size, 0);
        println!(
            "[l2] recommended hit_ratio для {} MB region = {:.3}",
            w_size / (1024 * 1024),
            ratio
        );
        assert!(
            ratio >= 0.0 && ratio <= 1.0,
            "ratio out of [0,1]: {}",
            ratio
        );
    }

    /// End-to-end set / reset cycle on substrate-sized buffer.
    #[test]
    #[ignore = "requires GPU"]
    fn set_then_reset_persistent_succeeds() {
        // Allocate a buffer matching substrate's w_recurrent BF16 size (~40 MB).
        let bytes = 4506usize * 4506usize * 2; // BF16 = 2 bytes per element
        unsafe {
            let mut ptr_v: *mut c_void = ptr::null_mut();
            let rc = cudaMalloc(&mut ptr_v as *mut *mut c_void, bytes);
            assert_eq!(rc, 0, "cudaMalloc failed: {}", rc);
            assert!(!ptr_v.is_null());

            let ratio = L2Persistence::recommended_hit_ratio(bytes, 0);
            let r = L2Persistence::set_persistent(ptr_v, bytes, ratio, ptr::null_mut());
            assert!(r.is_ok(), "set_persistent failed: {:?}", r);

            let r = L2Persistence::reset_persistent(ptr::null_mut());
            assert!(r.is_ok(), "reset_persistent failed: {:?}", r);

            cudaFree(ptr_v);
        }
    }
}
