# Changelog

## v0.2.0 (2026-11-30)

The version described in the SEMSWS paper submitted to Seismica is v0.1.0
(Zenodo, doi:10.5281/zenodo.21124594). This release changes the licence and
adds most of what follows; configs written for v0.1.0 still run, with the
renamed keys read under their old names and a warning.

### Licence

- GPL-3.0-or-later. v0.1.0 stays
  under BSD-3-Clause.

### Added

- Global and regional simulations: cubed-sphere meshes of the whole Earth or
  a chunk (`sphere_mesh`), 1D reference models evaluated at the quadrature
  points, CRUST1.0, surface relief, the ocean as a load, and sources and
  receivers in geographic coordinates.
- Anisotropic elastic media (Voigt moduli and Thomsen-type parameterisations)
  in 2D and 3D, with sensitivity kernels.
- DAS: fibres laid on the surface, the seafloor or in a borehole, channels
  with their gauge and moving average, strain or strain rate,
  and DAS data in FWI.
- Observation files (format 4.0) built by `make_observation` on the mesh, and
  read by forward and inversion runs.
- Gauss-Newton products: `simulation.mode` `born`, `gn_hvp` and
  `linearized_residual`.
- Misfits: `cc_pair` (with `cc_pair_normalize`) and `envelope`, beside
  `l2_waveform` and `normalized_correlation`.
- Receivers and sources placed relative to a datum (`relative_to`,
  `depth_below`).
- `semsws --check`, which sets a run up and reports the mesh without taking a
  step. `evaluate_mesh` now prints the same report.
- Tools: `sphere_mesh`, `make_observation`, `field_dot`, `model_grid`,
  `normal_modes`, `tag_interface`.
- `simulation.scaling: auto`: the solve runs in units chosen from the run.

### Changed

- Renamed config keys (the old names are still read, with a warning):

  | v0.1.0 | now |
  |---|---|
  | `receivers.line.count` | `receivers.line.n_points` |
  | `inversion.kernel_dir` | `inversion.kernel_directory` |
  | `inversion.checkpoints.n` | `inversion.checkpoints.n_checkpoints` |
  | `mesh.prepart_mfem.nparts` | `mesh.prepart_mfem.n_parts` |
  | `dft.stride` | `dft.interval` |
  | `box.ppw` (box mesher) | `box.topography_nodes` |

- Attenuation is integrated at second order in dt.
- An attenuating fluid relaxes its bulk modulus, kappa(w) = kappa_U r(w): the
  memory variables act on the stiffness and the fluid-solid interface, and
  point sources are added unrelaxed. Only the stiffness was relaxed before,
  which gave the fluid a complex density instead: the same phase velocity,
  but a different impedance at an interface. The adjoint, the sensitivity
  kernels and the Born and gn_hvp runs follow.
- Attenuation files are given as `qinv_kappa` and `qinv_mu`; `qkappa` and
  `qmu` there are refused with the new name.

### Removed

- The AD sensitivity backend: the hand-written kernels are the only ones.
- `boundary.free_surface`.
- `examples/fun`.
