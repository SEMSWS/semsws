# Data

Where the datasets the mesher and the run read by name are kept. None of them
is shipped with the repository: each is fetched by a script that checks it
against the bytes the code was developed and tested with.

## `crust1.0/`

CRUST1.0 — Laske, Masters, Ma & Pasyanos (2013), a one-degree global crustal
model in eight layers. <https://igppweb.ucsd.edu/~gabi/crust1.html>

**Not redistributed here.** CRUST1.0 states no terms: there is no licence, no
copyright notice and no redistribution clause in its `readme` or on the UCSD
page. Nothing grants the right to ship it under this repository's licence, so
it is downloaded from its authors instead.

### Fetching

From the repository root:

```bash
./scripts/fetch_crust1.sh                 # into data/crust1.0
./scripts/fetch_crust1.sh /some/dir       # anywhere else
```

The script downloads <https://igppweb.ucsd.edu/~gabi/crust1/crust1.0.tar.gz>,
unpacks the four tables and the model's `readme` (as `readme.txt`), and checks
the tables against these SHA-256 sums before writing anything:

```
77ea8ef6407643944aea4a7ba2e839ae302aa319227361572ca8af11cbe8b2cf  crust1.bnds
3d784c285e818e554a39987c7cc06cfb076cb8e50451213448167be6978d52f3  crust1.vp
7e0c5d5fa4c1215dcab44555b9f323937e54555706d1cafaf5527f0730a66d72  crust1.vs
12ff9b679ee8bd6d08005d894d0e0d92fb3f14e5f564d18eb4e29a843325c70f  crust1.rho
```

These are the tables this repository carried until it stopped shipping them,
and the UCSD archive (dated 2013-08-28) reproduces them byte for byte. A
mismatch stops the script with nothing written. Running it again when the
tables are already in place downloads nothing. The Fortran readers in the
archive are left out.

Four tables of 64800 lines, one per one-degree cell, latitude running north to
south and longitude west to east; 15 MB in all.

### Using it

```yaml
material:
  crust1:
    enabled: true
    directory: data/crust1.0
```

or `mode: crust1` in a `by_attribute_mixed` table, and `sphere_mesh -crust1
data/crust1.0`, where it decides the element sizes as well as the properties
— the crust is where the resolution is decided, and PREM says 3.2 km/s at the
top of it where CRUST1.0 says 0.44 in a sediment basin.

`crust1` as a name is looked up in `$SEMSWS_DATA/crust1.0`, then in `data/` up
to four directories above the working directory (`src/geo/DataPath.cpp`).
Set `SEMSWS_DATA` to keep the model somewhere else.

Without it, the tests that read it — `geo_crust1_test`,
`geo_crust1_surface_test`, `material_mixed_radial_test`,
`sphere_mesh_tool_test` and `test/consistency/test_moho_datum.py` — report a
skip and name the script, rather than passing with nothing asserted.

### Citation

> Laske, G., Masters, G., Ma, Z. and Pasyanos, M., "Update on CRUST1.0 - A
> 1-degree Global Model of Earth's Crust", Geophys. Res. Abstracts, 15,
> EGU2013-2658, 2013.

## Not fetched

**Topography.** ETOPO1 is 900 MB and GEBCO larger. Both are a `-topo` away and
neither belongs in a git repository.
