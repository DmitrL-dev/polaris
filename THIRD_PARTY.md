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

## Data

The exams on real weather use public records of others. The MITNC-1.0 grant does not
cover those records, only our work on them.

- **Hourly observations.** Menne, Matthew J.; Noone, Simon; Casey, Nancy W.; Dunn,
  Robert H.; McNeill, Shelley; Kantor, Diana; Thorne, Peter W.; Orcutt, Karen;
  Cunningham, Sam; Risavi, Nicholas. 2023. Global Historical Climatology Network-Hourly
  (GHCNh). 87 U.S. airports, 2016–2025. NOAA National Centers for Environmental
  Information. https://doi.org/10.25921/jp3d-3v19. Accessed in December 2026.
  NOAA gives no warranty for the data.
- **Station forecasts.** GFS MOS of the US National Weather Service, from the archive of the
  Iowa Environmental Mesonet of Iowa State University, which places its materials in the
  public domain and gives no warranty. https://mesonet.agron.iastate.edu/mos/

The files `research/weather/data/SOURCES.tsv` and `research/weather/data/fetch.sh` say where
every table came from.
