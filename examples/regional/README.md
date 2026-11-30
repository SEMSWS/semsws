# Regional examples

One face of the cubed sphere, rotated onto wherever you are working. Same
mesher, same solver and same config as the whole-Earth examples; what differs
is that a region has artificial boundaries to absorb at.

| | what it shows |
|---|---|
| `1_chunk.yaml` | a chunk aimed by centre and azimuth, with a spherical sponge |
| `2_geographic_box.yaml` | the same aimed at a latitude/longitude box instead |

```bash
cd examples/regional
sphere_mesh --config 1_chunk.mesh.yaml
mpirun -np 4 semsws --config 1_chunk.yaml
```

## Aiming a chunk

`latitude`, `longitude` and `azimuth` place it; `width_along` and
`width_across` size it. The azimuth turns the axis that `width_along` and
`n_along` refer to, so pointing the long side down a trench or along a
great-circle path renames nothing.

`box` is the other way in: four numbers off a map, `lat_min lat_max lon_min
lon_max`, and the centre and widths follow. A chunk is bounded by great circles
and a box by parallels, so a box can only be covered and never matched — the
mesher reports the overhang rather than leaving it to be discovered:

```
Covering box 30.00..46.00 N, 128.00..146.00 E
  centre 38.185 N 137.000 E, widths 18.744 x 19.329 deg, overhang 36.9%
```

Depth is worth a thought. A wave arriving at the far edge turns at roughly
25 km per degree of width, so a domain much shallower than that loses the
arrival it was built for. The mesher says so when it looks short.

## Element counts

`n_along: 0` lets the doubling solver choose from the model, which is what
resolves it. Give a number instead and the plan says how far short it falls:

```
NOT resolved  50.0% of the radial range, worst by a factor of 1.63 at 6363.50 km
the model asks for a surface count of 53 x 21 and this plan was told to use 32 x 13
```

Either is legitimate — the second is how a cheap trial run gets made — but the
plan will not let it be an accident.

## Absorbing boundaries

A chunk's lateral faces are planes through the origin and its floor is a
sphere. None of those is a face of an axis-aligned bounding box, which is what
the Cartesian sponge measures distance to, so a spherical mesh wants:

```yaml
boundary:
  absorbing:
    geometry: spherical
    sides: [bottom, front, right, back, left]
    thickness: 250000.0
    alpha: 8.0
```

That is stated rather than detected from the mesh. A sponge that silently
measured the wrong distance would absorb in the wrong place and look like a
physics problem.

The free surface is never damped and needs no naming: it is the outer radius,
and only the inner one is ever treated as an absorbing shell.

## The 1D model

`prem` or `prem_one_crust`, by name. The mesh is cut at that model's
discontinuities and its velocities decide the element sizes; the run evaluates
it at the quadrature points.

Writing a model of your own is not supported: the discontinuities a mesh is cut
at are the mesh's own structure, and moving them is a mesh question rather than
a material one. What *is* free is the material -- see `material.format:
by_attribute_mixed`, which names a mode per attribute, so any band can be
replaced by a grid or a constant without moving the interface it sits between.
