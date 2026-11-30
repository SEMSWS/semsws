# semsws-viz

Movies and figures from SEMSWS whole-Earth runs: the globe and great-circle
cutaway from the `surface` / `great_circle` wavefield snapshots, and record
sections and shot gathers from a line of receivers written as an HDF5 bundle.

```bash
cd viz && pip install -e ".[taup,movie,dev]"    # taup: obspy, for `phases`
semsws-viz -h
```

| Subcommand | What it makes |
|---|---|
| `cutaway` | frames of the globe (`--whole`) or the great-circle cutaway; `--ps half\|P\|S` for the P/S split (needs `fields: [VEL, DIV, CURL]`), `--regions` for one colour scale per layer |
| `record-section` | record section of a receiver line (Z/R/T), envelope or signed; a still, or frames timed like `cutaway`'s |
| `wiggle` | wiggle-trace shot gather; still or frames |
| `phases` | envelope record section with TauP travel-time curves, R/G lines, ScS reverberations; `--mantle` adds the 400/670 km reflections |
| `compose` | two frame sequences side by side, the receiver line drawn on the globe (`--view whole`) or as degree ticks on the disc rim (`--view cutaway`) |
| `movie` | frames to mp4 plus a light 720p version |
| `modes-compare` | a receiver line against modeslib `nms` mode sums (all and n = 0), with per-band lags |
| `compare-runs` | two runs snapshot by snapshot, e.g. `simulation.scaling: off` against `auto` |
| `dispersion` | phase-velocity error of the GLL discretisation against points per wavelength |

## What a run has to write

- **Snapshots** for `cutaway`: `output.wavefield` entries of type `surface` and
  `great_circle` (with `fields: [VEL, DIV, CURL]` for `--ps`), giving
  `vis/{solid,fluid}/wavefield/{surface,great_circle}/` and their `times.txt`.
- **A receiver line** for `record-section`, `wiggle`, `phases`, `modes-compare`:
  receivers named with a common prefix (`GC000`, `GC001`, ...) on one great
  circle starting at the source, written with `formats: [hdf5]` and
  `frame: cartesian`. The tools rotate to Z (up), R (along the line) and T
  (across it) themselves and refuse a zne bundle.

`--t0` is the run time of the origin (the wavelet delay) everywhere; frames of
`cutaway`, `record-section` and `wiggle` made with the same `--t0`, `--interp`
and snapshot `times.txt` are the same instants and can go through `compose`.

`examples/global/render/kumamoto2026.sh` makes the whole set for the 2026
Kumamoto runs.

## Tests

```bash
cd viz && pytest
```
