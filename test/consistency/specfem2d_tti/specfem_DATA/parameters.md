# The SPECFEM2D run behind `../ref`

SPECFEM2D, devel `47b2b79`. Start from that commit's own `DATA/Par_file` and
`DATA/SOURCE` and give them the values below; nothing else there (images,
dumps, kernels, an external mesh) reaches the seismograms.

| `Par_file` | value |
|---|---|
| `SIMULATION_TYPE` | 1 |
| `P_SV`, `AXISYM` | true, false |
| `NPROC` | 1 |
| `NSTEP`, `DT` | 2800, 5e-4 s |
| `time_stepping_scheme` | 1 (Newmark) |
| `NGNOD` | 9 |
| `MODEL` | default |
| every attenuation switch | false |
| `NSOURCES`, `force_normal_to_surface`, `USER_T0` | 1, false, 0 |
| `seismotype`, `NTSTEP_BETWEEN_OUTPUT_SAMPLE` | 1 (displacement), 1 |
| `save_ASCII_seismograms`, `use_existing_STATIONS` | true, true |
| `anglerec`, `rec_normal_to_surface` | 0, false |
| `PML_BOUNDARY_CONDITIONS`, `STACEY_ABSORBING_CONDITIONS` | false, false |
| `read_external_mesh`, `interfacesfile` | false, `interfaces.dat` |
| `xmin`, `xmax`, `nx` | 0, 8000 m, 80 |
| `nbregions` | 1: elements 1-80 by 1-80, material 1 |
| `nbmodels` | 1, anisotropic (type 2) |

The material is rho 2500 kg/m^3 with, in Pa, c11 2.6704015881e10,
c13 9.4450731356e9, c15 -1.9570639059e9, c33 2.3329015881e10,
c35 -9.6577183188e8, c55 8.3580441187e9 and the rest zero.

`SOURCE`: a force (`source_type` 1) at (4000, 4000) m, inside the medium
(`source_surf` false), upward (`anglesource` 0), a Ricker
(`time_function_type` 1) at `f0` 5 Hz with no shift, `factor` 1e10.

`STATIONS` and `interfaces.dat` are the files used.
