<p align="center">
  <img src="assets/logofinal.png" alt="SEMSWS Logo" width="800">
</p>

<p align="center">
  <a href="https://github.com/SEMSWS/semsws/actions/workflows/build.yml"><img src="https://github.com/SEMSWS/semsws/actions/workflows/build.yml/badge.svg" alt="Build"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later"></a>
  <a href="https://isocpp.org/"><img src="https://img.shields.io/badge/C%2B%2B-17-blue.svg" alt="C++17"></a>
  <a href="https://mfem.org/"><img src="https://img.shields.io/badge/built%20on-MFEM-orange.svg" alt="MFEM"></a>
</p>

<p align="center">
  <img src="assets/semsws_banner.png" alt="Wavefields at three scales: a whole-Earth run, a regional cubed-sphere chunk over Japan with its mesh, and an exploration-scale fluid-solid run in the Marmousi model under water, with its mesh" width="900">
</p>

---

**SEMSWS** (Spectral Element Method — Seismic Wave Simulator) simulates seismic
waves from the exploration scale to the whole Earth, and computes the gradients
for full-waveform inversion. It is written in C++17 on
[MFEM](https://mfem.org/), runs in parallel with MPI, and runs on GPUs (CUDA,
HIP) from the same source.

## What it does

**Physics**
- Acoustic, elastic, viscoelastic (constant Q, generalized Zener) and coupled
  fluid–solid wave propagation, in 2D and 3D
- Anisotropic elastic media: C_ij, Thomsen and azimuthal parameterisations

**Scales**
- Exploration scale, regional and global simulations; regional and global
  runs on cubed-sphere meshes built by `sphere_mesh`

**Inversion**
- Adjoint sensitivity kernels for velocities, density, attenuation (1/Q) and
  anisotropic parameters, with optimal (Revolve) checkpointing
- Gauss–Newton Hessian-vector products (Born)

**Running**
- MPI on CPUs and GPUs, in single or double precision
- Spack recipes for CPU and GPU builds
- A Python driver (`driver/`) runs many shots of one survey

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMFEM_DIR=<mfem-build-or-install>
cmake --build build -j
mpirun -np 4 build/src/semsws --config config.yaml
```

Everything a run does is set in one YAML file. The manual covers installation
(with Spack or CMake), every configuration key, the tools and the examples:

- [`manual/semsws_manual_EN.pdf`](manual/semsws_manual_EN.pdf) — English
- [`manual/semsws_manual_JA.pdf`](manual/semsws_manual_JA.pdf) — 日本語

Changes since the paper's version are in [CHANGELOG.md](CHANGELOG.md).

## Citation

The paper submitted to Seismica (Mukumoto et al.) describes v0.1.0, archived on
Zenodo: doi:[10.5281/zenodo.21124594](https://doi.org/10.5281/zenodo.21124594).

## Third-party components

SEMSWS depends on the following projects; each has its own license:

- [MFEM](https://mfem.org/) — finite element library (BSD-3)
- [hypre](https://github.com/hypre-space/hypre) — preconditioners and solvers (Apache 2.0 / MIT)
- [METIS](https://github.com/KarypisLab/METIS) — mesh partitioning (Apache 2.0)
- [HDF5](https://www.hdfgroup.org/solutions/hdf5/) — data format (BSD-3)
- [ADIOS2](https://github.com/ornladios/ADIOS2) — parallel I/O (Apache 2.0)
- [yaml-cpp](https://github.com/jbeder/yaml-cpp) — YAML parser (MIT)
- [NetCDF](https://www.unidata.ucar.edu/software/netcdf/) — Cubit / Exodus mesh input (BSD-3), optional
- [FFTW](https://www.fftw.org/) — FFTs (GPL-2.0-or-later), optional
- [pocketfft](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) — FFTs when FFTW is not used (BSD-3), bundled in `third_party/`
- [CRUST1.0](https://igppweb.ucsd.edu/~gabi/crust1.html) — crustal model, not shipped (`scripts/fetch_crust1.sh`)

## Acknowledgements

SEMSWS is built on MFEM; we thank the MFEM developers for the library and
their support. Much of the refactoring and many of the improvements since
v0.1.0 were made with the help of Claude (Anthropic).

## License

SEMSWS is released under the [GNU General Public License, version 3 or
later](LICENSE). Releases up to 2026-07-15 remain
available under the BSD 3-Clause License.
