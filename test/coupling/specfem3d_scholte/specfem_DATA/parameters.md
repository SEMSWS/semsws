# The SPECFEM3D run behind `../ref`

SPECFEM3D Cartesian, devel `7e77ed7`, with meshfem3D and the constant-tensor
step of `test/consistency/specfem3d_tti/specfem_DATA/parameters.md`. The
values given there hold here except:

| `Par_file` | value |
|---|---|
| `NSTEP`, `DT` | 2500, 4e-4 s |
| `USE_FORCE_POINT_SOURCE` | false |
| `SAVE_SEISMOGRAMS_PRESSURE` | true (with displacement) |

| `Mesh_Par_file` | value |
|---|---|
| `LATITUDE_MIN`/`MAX`, `LONGITUDE_MIN`/`MAX` | 0, 1200 m |
| `DEPTH_BLOCK_KM` | 0.7 |
| `NEX_XI`, `NEX_ETA` | 30 |
| `NMATERIALS` | 2: water (1) rho 1000, vp 1500, Q 9999, no anisotropy, acoustic domain (1); rock (2) rho 2000, vp 2400, vs 1000, Q 9999, anisotropy flag 2, elastic domain (2) |
| `NREGIONS` | 2, over all 30 x 30 columns: layers 1-12 the rock, 13-20 the water |

`aniso_cij.txt`, `STATIONS`, `CMTSOLUTION` and the interface files are the
files used.
