# Whole-Earth examples

Five configurations of the same planet, from the one the code was validated in
to the one a comparison against recorded data wants.

| | what it adds | data needed |
|---|---|---|
| `1_prem_spherical` | the validated case: sphere, no ocean, no Q | none |
| `2_prem_spheroid` | the reference ellipsoid, and PREM's Q | none |
| `3_topography` | surface relief from an elevation grid | ETOPO1 or GEBCO |
| `4_crust1_and_ocean` | a laterally varying crust, water as a load | ETOPO1, CRUST1.0 (`scripts/fetch_crust1.sh`) |
| `5_geographic_model` | a tomographic model in one band | bundled, 62 KB |

Each comes as two files: `<name>.mesh.yaml`, which builds the mesh, and
`<name>.yaml`, which runs on it.

Example 4 needs CRUST1.0, which is not shipped with the repository. Fetch it
first, once, from the repository root:

```bash
./scripts/fetch_crust1.sh      # into data/crust1.0, checksums verified
```

Read them in order. Each of the first four is the previous with one idealisation
removed, and says what removing it costs. The fifth branches off the second
rather than the fourth: what it removes is the assumption that the Earth is the
same in every direction, and it removes it without needing a crust or a relief
map, so it is readable on its own.

## Running one

```bash
cd examples/global
sphere_mesh --config 1_prem_spherical.mesh.yaml            # about a minute, 20 MB
mpirun -np 4 semsws --config 1_prem_spherical.yaml
```

Two files, because in practice there are three steps and the mesh is not in the
same place twice:

```bash
sphere_mesh --config 1_prem_spherical.mesh.yaml            # earth.mesh
partition_mesh --parts 64 earth.mesh parts/               # parts/mesh.mesh.NNNNNN
mpirun -np 64 semsws --config 1_prem_spherical.yaml    # mesh.file: parts/mesh.mesh
```

A run config is a semsws config. It says where the mesh is and nothing about how
one is made; the geometry, the model and the ellipticity live in the mesh file
and are recorded beside the mesh itself, so the run reads them from there rather
than repeating them. Stating either of the last two in the run config is still
allowed, and is checked against the record.

The two formats are one format. A mesh config is a run config with the sections
a mesh does not need left out, so one file can still drive both tools when that
is what you want — which is why the keys have the same names and mean the same
things in both.

The mesher is a separate program on purpose. A whole-Earth mesh costs minutes
and hundreds of megabytes, is reused across every shot and every FWI iteration,
and is pre-partitioned before a large run. None of that belongs inside a job
that has already been allocated, and `-planonly` exists because the plan costs
milliseconds while the mesh it describes can want more memory than the machine
has:

```bash
sphere_mesh --config 3_topography.mesh.yaml -planonly      # what it would cost
```

The run never builds a mesh. If `mesh.file` is not there it stops and names the
command that makes it.

## The record beside the mesh

`sphere_mesh` writes `<mesh>.plan`, which holds two different statements: what the
mesh was built to *resolve* — frequency, points per wavelength, element counts,
the velocity assumed at every radius — and what it was built *from*.

The second exists because a mesh file records neither the model its bands were
cut against nor whether it was stretched onto the spheroid, and both are wrong
in silence. A station placed on the sphere against a spheroidal mesh is out by
up to 14 km, more than a crustal element is thick, so it lands in the wrong
layer and every waveform is wrong in a way that looks like physics.

So the run reads the record and refuses to start against a mesh built from
something else:

```
2_prem_spheroid.mesh was not built for this run:
    mesh.ellipticity: the mesh was built with false, this run asks for true
Either rebuild the mesh with
    sphere_mesh --config 2_prem_spheroid.mesh.yaml
or put the config back to what the mesh was built from.
```

`partition_mesh`, `refine_mesh` and `combine_mesh` carry the record forward, so
the route to a large run keeps it:

```bash
sphere_mesh --config 1_prem_spherical.mesh.yaml
partition_mesh --parts 64 1_prem_spherical.mesh parts/
# then mesh.type: prepart_mfem, directory: parts/
```

## Material attributes

The material is written a band at a time, in `materials/`:

```yaml
attributes:
  1:  {mode: radial_1d, model: prem}   # inner_core
  ...
  11: {mode: radial_1d, model: prem}   # lower_crust
  12: {mode: radial_1d, model: prem}   # upper_crust
```

`mode: radial_1d` evaluates the model where the solver asks, so a band keeps
the gradient inside it — PREM's outer core moves 22% across one band and its
lower mantle 19%, which one constant per band cannot say.

To put something else in a band, change that band's line. The interfaces do not
move: where the bands are was decided when the mesh was built, so a grid or a
constant slots in between the same two boundaries.

```yaml
  11: {mode: grid,     model: my_lower_crust.txt}
  12: {mode: constant, vp: 5800.0, vs: 3200.0, rho: 2600.0}
  11: {mode: crust1}                              # CRUST1.0, from data/
```

`crust1` is a name, the way `prem` is. `scripts/fetch_crust1.sh` puts the model
under `data/`, so nothing says where it is; a path still works for a copy kept
elsewhere.

Putting the Moho on that crust as well is a second, separate ask, and the
crust still has to be named in the mesh's config -- `moho: crust1` alone is
refused rather than reading CRUST1.0 by default:

```yaml
mesh:
  cubed_sphere:
    moho: crust1
material:
  crust1: {enabled: true, directory: crust1}
```

Without it a crustal model still decides the element sizes — that is
resolution — while the band boundary stays on the sphere PREM puts it on.
Measured on a chunk: the Moho interface is flat to 0.000 m without, and carries
7440 m of relief with.

The attribute numbers are the mesh's own, and come from the model's layers and
the mesh's radial range together — a whole Earth on PREM has twelve, a chunk
that stops in the lower mantle has its attribute 1 on the model's fourth layer.
They are neither chosen nor guessable, so read them off before writing the
material file. `-planonly` costs milliseconds and builds nothing:

```bash
sphere_mesh --config 1_prem_spherical.mesh.yaml -planonly
```

```
Material regions
  attribute  layer                       bottom [km]       top [km]
  1          inner_core                       610.75        1221.50
  2          outer_core                      1221.50        3480.00
  3          d_double_prime                  3480.00        3630.00
  ...
  12         upper_crust                     6356.00        6371.00
```

For PREM that is why the examples read `fluid: [2]` and `solid: [1, 3 … 12]`.
A different model has different layers and therefore different numbers; run the
mesher once and read them off.

## A model of your own

`5_geographic_model` puts a tomographic model into one band. It is example 2
with attribute 9 — PREM's low-velocity zone, 80 to 220 km — read from a table
instead of from PREM, and the config end of that is one line:

```yaml
  9:  {mode: radial_1d, model: prem}
  9:  {mode: geographic_grid, model: ../models/lvz_220_80_slow.txt}
```

Nothing else moves. The mesh is unchanged, the bands are where they were, and
the ten other lines of `materials/prem_geographic_solid.yaml` are the ten lines
of `materials/prem_solid.yaml`.

**The file says what it is; the config only names it.** A model is a header line
and a row per point:

```
latitude  geographic
columns  lon lat depth  vp vs rho qkappa qmu
-180 -90 80000 8076.248 4470.515 3374.706 57827 80
-165 -90 80000 8076.248 4470.515 3374.706 57827 80
```

`columns` is the header row of a spreadsheet: it names, in order, what the
numbers are. Which vertical the file uses — `depth` or `radius` — which
latitude, and where the levels lie all come out of the file too, so the config
has no keys for them and cannot contradict them. `model` is the only key
`mode: geographic_grid` takes.

**Row order is not part of the meaning.** Every row carries the coordinates of
its own point, so the reader sorts and recovers the lattice. Shuffle the file,
reverse it, write it with latitude varying fastest: it means the same thing.
That is the whole reason the coordinates repeat, and it is what the old
`nx ny nz` header could not do — hand that one its rows in a different nesting
order and it loaded happily with the model permuted, which on a globe is a
rotated Earth. A Cartesian grid is the same format now, `columns x y z`;
`tools/grid_to_columns.py` converts an old file, and the refusal names it.

**The load report is the check.** The run prints what it understood before it
uses it, and reading it is faster than being surprised later:

```
models/lvz_220_80_slow.txt: 24 lon x 13 lat x 4 depth = 1248 points
  lon           -165 ..        195  wraps
  lat            -90 ..         90  geographic
  depth           80 ..        222  km below sea level
            (radius 6291 .. 6149 km, surface 6371 km)
  vp         7607.58 ..    8076.25  m/s
  vs         4207.52 ..    4470.52  m/s
  ...
  every longitude is inside the model, and a point past the outermost latitude
  takes the pole row
  a point above the shallowest level, 80 km below sea level, takes that level
```

A swapped `lon`/`lat` shows up here as a latitude of 130, and velocities given
in km/s are refused outright with the unit named.

**The grid is the model's resolution, not the mesh's.** The one here is 15
degrees and three levels, against a mesh built for 5 s waves. That is the usual
case rather than a mistake: a published model is coarse and the solver
interpolates. It also keeps the file at 62 KB, which is what may be checked in
here — a 1°×1° global model with 40 levels is 117 MB, and read on every rank.
Per band, through `by_attribute_mixed`, is how a large one is kept in hand: no
single file then spans the whole depth range.

**The band has to be inside the file.** A point above the shallowest level takes
that level and the report says so; a point below the deepest is refused, because
continuing the last level would put a reflector exactly where the file happened
to stop. That is stricter than it first looks, and worth knowing before you
generate one: a band cut at 220 km is not a surface the mesh lies on. At
geometry order 2 the element faces are quadratics through nodes on that sphere
and bow inwards between them, so this mesh reaches 149 m past it, and a file
stopping at exactly 220 km is refused. Give the deepest level a kilometre or two
of margin.

`model_grid` builds the starting point:

```bash
build/src/model_grid -m prem -layer lvz_220_80 \
    -lon '-180 165 24' -lat '-90 90 13' -z '80 220 3' -q -p 7
```

It samples PREM or the fetched CRUST1.0 onto a lattice and writes this format,
which is what makes a grid comparable against the library it came from. It will
not write the margin above, though: a level outside the layer would be that
layer stated over a range it does not occupy, and it refuses rather than doing
that quietly. Both refusals are right, and the gap between them is closed where
such gaps belong — in a converter. `models/make_lvz_anomaly.py` runs the command
above, continues the bottom level two kilometres along the layer's own gradient,
and adds the anomaly; the model file it writes is checked in, so nothing has to
be run to try the example.

The anomaly is the other half of why that script exists. PREM's low-velocity
zone is the same everywhere, so a file holding it unaltered would be
waveform-identical to the `mode: radial_1d` line it replaces and would
demonstrate nothing. What is in the file is PREM with a −5% blob in `vp` and
`vs` at 35 N, 145 E, falling off over 30 degrees — invented, and the file's own
header says which of its numbers are PREM's and which are not. MAJO and INCN see
through it and PAB and SUR do not, so differencing against example 2, whose
source is the same event, leaves the blob.

## What is not here

**Topography.** ETOPO1 is 900 MB and GEBCO larger; the path in the configs is a
placeholder. **CRUST1.0** is not shipped either: `scripts/fetch_crust1.sh`
downloads it into `data/crust1.0` — see `data/README.md`.

No mesh is checked in; every one is regenerated by the two commands above.

Some output is, and the line here used to claim otherwise: `prem_spherical/`
holds 27 traces and a log from a run of example 1, and `summary.txt` is a run's
summary that a later run overwrites — `simulation.summary_file` is taken from
the working directory, not from `simulation.directory`, so running any of these
from this directory lands on it. It is a tracked file, so `git status` says so;
`git checkout -- summary.txt` puts it back.

`5_geographic_model` also checks in the model it reads,
`models/lvz_220_80_slow.txt`, 62 KB. That is input rather than output, and the
script beside it regenerates it.

## Snapshots for a globe

Two wavefield formats sample a whole-Earth run where a globe renderer wants
it, instead of on a Cartesian grid:

```yaml
vis:
  directory: ./vis
  wavefield:
    enabled: true
    interval: 500            # steps between snapshots
    fields: [VEL]
    formats:
      # The free surface on a latitude-longitude grid. A sample over the
      # ocean, which is not meshed, drops to the first depth that is inside
      # the solid -- the sea floor -- and coords.f32 records which.
      - {type: surface, spacing: 1.0}
      # A disc through the centre of the Earth, containing the great circle
      # that leaves (latitude, longitude) at azimuth. Each side writes the
      # samples it holds and NaN elsewhere, so the fluid core and the solid
      # around it are one picture once the two files are merged.
      - {type: great_circle, latitude: 32.54, longitude: 130.69,
         azimuth: 90.0, n_angle: 720, n_radius: 300}
```

Files are raw little-endian float32 under
`<vis>/<side>/wavefield/<surface|great_circle>/`, one value per sample, with
`info.txt` (layout and sizes), `coords.f32` and `times.txt` beside them.
Vectors are rotated before they are written: `up`/`north`/`east` on the
surface, `radial`/`along`/`normal` on the disc. A scalar side (the fluid)
writes one file per field with no component suffix.

Movies and figures are drawn from these files by `semsws-viz` (the package in
`viz/`, `pip install -e viz`): `semsws-viz cutaway` for the globe and the
disc, and `record-section`, `wiggle` and `phases` for a line of receivers
written as an HDF5 bundle. `render/kumamoto2026.sh` makes the whole set for
the 2026 Kumamoto runs and is the worked example of how the pieces fit.
