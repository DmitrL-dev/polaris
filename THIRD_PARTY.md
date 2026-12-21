# Third-party notices

The top-level MITNC-1.0 grant covers original work that the project has
the right to license. Upstream components retain their terms. This source
tree includes three local Cargo patches. The original notices are included
in the folders below. Local modifications may be present.

| Crate | Version | Upstream notices |
|---|---|---|
| matrixmultiply | 0.3.10 | [MIT](native/assembly/vendor/matrixmultiply-0.3.10/LICENSE-MIT) · [Apache 2.0](native/assembly/vendor/matrixmultiply-0.3.10/LICENSE-APACHE) |
| ndarray | 0.16.1 | [MIT](native/assembly/vendor/ndarray-0.16.1/LICENSE-MIT) · [Apache 2.0](native/assembly/vendor/ndarray-0.16.1/LICENSE-APACHE) |
| rayon-core | 1.13.0 | [MIT](native/assembly/vendor/rayon-core-1.13.0/LICENSE-MIT) · [Apache 2.0](native/assembly/vendor/rayon-core-1.13.0/LICENSE-APACHE) |

The local matrixmultiply build script declares `has_aarch64_simd` for
Rust's configuration checks. This declaration leaves feature detection
unchanged. The portable replay test uses the existing locked registry
crate `libm` 0.2.16 as a direct development dependency.

See [Cargo.lock](native/assembly/polaris-core/Cargo.lock) for exact registry
versions and checksums. Cargo downloads registry sources separately. This
package ships source only. No permission to relicense another project's
work is implied by use of the top-level license.
