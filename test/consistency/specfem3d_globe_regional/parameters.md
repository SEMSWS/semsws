# The SPECFEM3D_GLOBE runs behind `ref_prem`, `ref_aniso` and `ref_ti_prem`

SPECFEM3D_GLOBE v8.1.0 (`b6fa4b6`). Start from that version's own
`DATA/Par_file` and give it the values below.

| `Par_file` | value |
|---|---|
| `SIMULATION_TYPE` | 1 |
| `NCHUNKS` | 1 |
| `ANGULAR_WIDTH_XI_IN_DEGREES`, `..._ETA_...` | 20 |
| `CENTER_LATITUDE_IN_DEGREES`, `CENTER_LONGITUDE_IN_DEGREES` | 38, 141 |
| `GAMMA_ROTATION_AZIMUTH` | 0 |
| `NEX_XI`, `NEX_ETA` | 96 |
| `NPROC_XI`, `NPROC_ETA` | 2 |
| `MODEL` | `1D_isotropic_prem` for `ref_prem`, `1D_isotropic_prem_semsws_aniso` (below) for `ref_aniso`, `1D_transversely_isotropic_prem` for `ref_ti_prem` |
| `OCEANS`, `ELLIPTICITY`, `TOPOGRAPHY`, `GRAVITY`, `ROTATION`, `ATTENUATION` | false |
| `RECORD_LENGTH_IN_MINUTES` | 4 |
| `REGIONAL_MESH_CUTOFF`, `REGIONAL_MESH_CUTOFF_DEPTH` | true, 400 km |
| `REGIONAL_MESH_ADD_2ND_DOUBLING` | false |
| `ABSORBING_CONDITIONS`, `ABSORB_USING_GLOBAL_SPONGE` | false |
| `USE_LDDRK` | false |
| `USE_FORCE_POINT_SOURCE` | false |
| `NTSTEP_BETWEEN_OUTPUT_SAMPLE`, `OUTPUT_SEISMOS_ASCII_TEXT` | 1, true |
| `ROTATE_SEISMOGRAMS_RT`, `RECEIVERS_CAN_BE_BURIED` | false, true |

`STATIONS` and `CMTSOLUTION` (the same in every run) are the files used.

`ref_ti_prem` is the unmodified code.

`ref_aniso` needed two additions to the code, as there is no input for a
constant tensor in each point's local frame:

- a model name, `1D_isotropic_prem_semsws_aniso`: isotropic PREM with its
  spherical Moho honoured, and `ANISOTROPIC_3D_MANTLE` on (in
  `get_model_parameters.F90`);
- a subroutine called for every crust-mantle point when that flag is on (in
  `get_model.F90`). It reads `DATA/semsws_local_aniso.txt` once -- the 21
  moduli in Pa, the upper triangle of the Voigt matrix by rows with x east,
  y north, z up, then rho in kg/m^3 -- builds the fourth-order tensor, turns
  it by the matrix whose columns are the east, north and up vectors at the
  point's colatitude and longitude, and returns the moduli and rho divided by
  the code's scales (RHOAV, and RHOAV times the square of
  R_PLANET sqrt(pi G RHOAV)). vp and vs, which the mesher needs, are those of
  the nearest isotropic medium: kappa = (c11 + c22 + c33 + 2 (c12 + c13 +
  c23)) / 9, mu = (c11 + c22 + c33 - c12 - c13 - c23 + 3 (c44 + c55 + c66)) /
  15.
