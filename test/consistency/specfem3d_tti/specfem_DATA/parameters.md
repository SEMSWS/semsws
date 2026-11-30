# The SPECFEM3D run behind `../ref`

SPECFEM3D Cartesian, devel `7e77ed7`, with meshfem3D. Start from that commit's
own `DATA/Par_file` and `DATA/meshfem3D_files/Mesh_Par_file` and give them the
values below.

| `Par_file` | value |
|---|---|
| `SIMULATION_TYPE` | 1 |
| `SUPPRESS_UTM_PROJECTION` | true |
| `NPROC` | 4 |
| `NSTEP`, `DT` | 1200, 1e-3 s |
| `LTS_MODE`, `USE_LDDRK` | false |
| `NGNOD` | 8 |
| `MODEL` | default |
| `ANISOTROPY` | true |
| `APPROXIMATE_OCEAN_LOAD`, `TOPOGRAPHY`, `GRAVITY`, `ROTATION`, `ATTENUATION` | false |
| `PML_CONDITIONS`, `STACEY_ABSORBING_CONDITIONS`, `BOTTOM_FREE_SURFACE` | false |
| `USE_SOURCES_RECEIVERS_Z` | true |
| `USE_FORCE_POINT_SOURCE`, `USE_RICKER_TIME_FUNCTION` | true |
| `NTSTEP_BETWEEN_OUTPUT_SAMPLE` | 1 |
| `SAVE_SEISMOGRAMS_DISPLACEMENT` | true, the other kinds false |

| `Mesh_Par_file` | value |
|---|---|
| `LATITUDE_MIN`/`MAX`, `LONGITUDE_MIN`/`MAX` | 0, 6000 m |
| `DEPTH_BLOCK_KM` | 6 |
| `INTERFACES_FILE` | `interfaces.dat` |
| `NEX_XI`, `NEX_ETA` | 40 |
| `NPROC_XI`, `NPROC_ETA` | 2 |
| `USE_REGULAR_MESH` | true |
| `NMATERIALS` | 1: rho 2500, vp 3000, vs 1732, Q 9999, anisotropy flag 2, elastic domain (2) |
| `NREGIONS` | 1: all 40 x 40 x 40 elements |

`aniso_cij.txt`, `STATIONS`, `FORCESOLUTION` and the interface files are the
files used.

SPECFEM3D has no input for a constant tensor of 21 moduli. Its model routine
for anisotropic materials (`src/generate_databases/model_aniso.f90`) was given
one more step: for a material with flag 2, replace the moduli it computed by
the 21 of `DATA/aniso_cij.txt`, read once, in Pa, the upper triangle of the
Voigt matrix by rows (c11, c12, ..., c16, c22, ..., c66) in the global
x, y, z frame. vp and vs above then only set the mesh's time step check.
