# SPDX-License-Identifier: GPL-3.0-or-later
"""Describe an acquisition and its observed data, and build the observation
file from it before any simulation.

    obs = Observation(dt=1e-3, n_samples=3000, space_dim=2)
    obs.add_fibre(Fibre("F", path=[[100, 0], [900, 0]], datum="surface",
                        channel_spacing=10.0, n_channels=81, gauge_length=20.0))
    shot = obs.add_shot(0, [Source.force((300, -20), f=(0, -1e9), stf=stf,
                                         datum="surface")])
    shot.add_data("F", "DAS_RATE", traces)            # (81, 3000)
    obs.build("observation.h5", config="sim.yaml")    # runs make_observation

`write_input` writes the description and the data; `make_observation` (C++)
places it on the mesh with the solver's own placement and writes the file the
solver reads. See the observation-file chapter of the manual for every rule.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from . import observation_schema as S

Ref = tuple  # (receiver name, key, sub): sub is "x"/"y"/"z", a channel number, or None


@dataclass
class Station:
    """A station. In a geographic file `position` is (latitude, longitude,
    depth below `datum`, positive down) and the datum defaults to the free
    surface; otherwise (x, y[, z]) with its vertical measured from `datum`."""
    name: str
    position: Sequence[float]
    datum: str | None = None


@dataclass
class Fibre:
    name: str
    gauge_length: float
    path: Sequence[Sequence[float]] | None = None
    channels: Sequence[Sequence[float]] | None = None
    datum: str | Sequence[str] | None = None
    channel_spacing: float | None = None
    n_channels: int | None = None
    first_channel_at: float = 0.0
    gauge_anchor: str = "center"
    origin: Sequence[float] | None = None
    origin_datum: str | None = None
    #: What the interrogator adds to the gauge, along the fibre and centred on
    #: the channel: the light pulse, a box this long [m], and a moving average
    #: over this many channels average_spacing apart (a path's
    #: channel_spacing by default; channels= needs it given).
    pulse_length: float = 0.0
    spatial_average: int = 1
    average_spacing: float | None = None

    @property
    def count(self) -> int:
        return int(self.n_channels) if self.path is not None else len(self.channels)


@dataclass
class _Source:
    type: str
    position: Sequence[float] | tuple[str, int]
    stf: np.ndarray
    datum: str | None = None
    f: Sequence[float] | None = None
    m: Sequence[float] | None = None
    m_rtp: Sequence[float] | None = None
    stf_dt: float | None = None
    stf_t0: float | None = None


class Source:
    """A shot's source. `position` is a point, or a fibre channel ("F", k)."""

    @staticmethod
    def force(position, f, stf, datum=None, stf_dt=None, stf_t0=None) -> _Source:
        return _Source("force", position, np.asarray(stf, float), datum, f=f,
                       stf_dt=stf_dt, stf_t0=stf_t0)

    @staticmethod
    def moment_tensor(position, stf, m=None, m_rtp=None, datum=None, stf_dt=None,
                      stf_t0=None) -> _Source:
        """m in the mesh's axes, or m_rtp = (Mrr, Mtt, Mpp, Mrt, Mrp, Mtp) as a
        catalogue gives it (a geographic file's only)."""
        return _Source("moment_tensor", position, np.asarray(stf, float), datum, m=m,
                       m_rtp=m_rtp, stf_dt=stf_dt, stf_t0=stf_t0)

    @staticmethod
    def pressure(position, stf, datum=None, stf_dt=None, stf_t0=None) -> _Source:
        return _Source("pressure", position, np.asarray(stf, float), datum,
                       stf_dt=stf_dt, stf_t0=stf_t0)


@dataclass
class Shot:
    shot_id: int
    sources: list[_Source]
    data: dict = field(default_factory=dict)      # (name, key) -> (data, weight)
    cc: list = field(default_factory=list)        # (pairs, cc, first_lag, weight)
    cc_noise: list = field(default_factory=list)  # per add_cc: (psd, df, jitter) or None
    zne: set = field(default_factory=set)         # (name, key) given as up, north, east

    def add_data(self, name: str, key: str, data, weight=None, zne: bool = False) -> None:
        """`zne`: a 3-component record on a globe, given as (up, north, east) at
        the station, its weight too; the solver turns it to x/y/z with
        the station's own frame, and weights that differ between Z, N and E
        (the vertical alone, say) are applied in that frame."""
        if (name, key) in self.data:
            raise ValueError(f"shot {self.shot_id}: {key} of '{name}' given twice")
        self.data[(name, key)] = (np.asarray(data), weight)
        if zne:
            self.zne.add((name, key))

    def add_cc(self, pairs: Sequence[tuple[Ref, Ref]], cc, first_lag: float,
               weight=None, noise_psd=None, noise_df: float | None = None,
               jitter: tuple | None = None) -> None:
        """`noise_psd` (pairs, n_freq) is the power spectrum of the noise on
        each pair's correlation, on frequencies k * `noise_df`, 0 where a
        frequency is not used; `jitter` = (variance, width, (fmin, fmax)) the
        arrival-time jitter it carries. Either every add_cc of a shot gives a
        noise model, on one df and one jitter, or none does."""
        self.cc.append((list(pairs), np.asarray(cc, float), float(first_lag), weight))
        self.cc_noise.append(None if noise_psd is None else
                             (np.asarray(noise_psd, float), noise_df, jitter))


def pairs_against(ref: Ref, others: Sequence[Ref]) -> list[tuple[Ref, Ref]]:
    """[(ref, o) for o in others]: ref is a in every pair."""
    return [(ref, o) for o in others]


def zne_to_xyz(data, x_azimuth: float) -> np.ndarray:
    """(up, north, east) components to the mesh's (x, y, z), for a mesh whose x
    axis points `x_azimuth` degrees clockwise from north (90: x is east).
    `data` is (3, n) or (n_rec, 3, n); the result has its shape."""
    d = np.asarray(data, float)
    if d.ndim not in (2, 3) or d.shape[-2] != 3:
        raise ValueError(f"zne_to_xyz: data of shape {d.shape}, expected (3, n) or (k, 3, n)")
    a = np.radians(x_azimuth)
    ex = np.array([np.cos(a), np.sin(a)])          # x axis in (north, east)
    ey = np.array([-np.sin(a), np.cos(a)])         # y: x turned 90 deg anticlockwise
    up, north, east = d[..., 0, :], d[..., 1, :], d[..., 2, :]
    x = ex[0] * north + ex[1] * east
    y = ey[0] * north + ey[1] * east
    return np.stack([x, y, up], axis=-2)


class Observation:
    """`geographic`: positions are (latitude, longitude, depth) on a globe or a
    chunk of one, placed radially; `geocentric_latitude` says which latitude."""

    def __init__(self, dt: float, n_samples: int, space_dim: int, t0: float = 0.0, *,
                 geographic: bool = False, geocentric_latitude: bool = False):
        if space_dim not in (2, 3):
            raise ValueError(f"space_dim must be 2 or 3, not {space_dim}")
        if geographic and space_dim != 3:
            raise ValueError("a geographic observation is 3D")
        self.geographic, self.geocentric = bool(geographic), bool(geocentric_latitude)
        if dt <= 0 or n_samples < 2:
            raise ValueError("dt must be positive and n_samples at least 2")
        self.dt, self.n, self.dim, self.t0 = float(dt), int(n_samples), int(space_dim), float(t0)
        self.stations: dict[str, Station] = {}
        self.fibres: dict[str, Fibre] = {}
        self.shots: dict[int, Shot] = {}

    def add_station(self, s: Station) -> None:
        self._new_name(s.name)
        self.stations[s.name] = s

    def add_fibre(self, f: Fibre) -> None:
        self._new_name(f.name)
        self.fibres[f.name] = f

    def add_shot(self, shot_id: int, sources: Sequence[_Source]) -> Shot:
        if shot_id < 0 or shot_id in self.shots:
            raise ValueError(f"shot id {shot_id}: must be 0 or more and not repeated")
        if not sources:
            raise ValueError(f"shot {shot_id} has no source")
        self.shots[shot_id] = Shot(int(shot_id), list(sources))
        return self.shots[shot_id]

    # --- writing -------------------------------------------------------------

    def write_input(self, path: str | Path) -> Path:
        """The description and the data, unplaced: make_observation's input."""
        self._check()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = h5py.string_dtype("utf-8")
        with h5py.File(path, "w") as f:
            f.attrs.update({S.ATTR_FORMAT_VERSION: S.FORMAT_VERSION, S.ATTR_DT: self.dt,
                            S.ATTR_T0: self.t0, S.ATTR_N_SAMPLES: np.int64(self.n),
                            S.ATTR_SPACE_DIM: np.int32(self.dim),
                            S.ATTR_COORDS: (S.COORDS_GEOGRAPHIC if self.geographic
                                            else S.COORDS_CARTESIAN),
                            S.ATTR_GEOCENTRIC_LATITUDE: np.int32(self.geocentric)})
            inp = f.create_group(S.GROUP_INPUT)
            st = inp.create_group(S.GROUP_STATIONS)
            names = list(self.stations)
            st.create_dataset(S.DATASET_NAME, data=np.array(names, dtype=object), dtype=text)
            st.create_dataset(S.DATASET_POSITION, data=np.array(
                [self.stations[n].position for n in names], float).reshape(-1, self.dim))
            st.create_dataset(S.DATASET_DATUM, data=np.array(
                [self._datum_of(self.stations[n].datum) for n in names], dtype=object), dtype=text)
            fg = inp.create_group(S.GROUP_FIBRES)
            for fib in self.fibres.values():
                self._write_fibre(fg.create_group(fib.name), fib, text)
            for shot in self.shots.values():
                self._write_shot(f.create_group(f"{S.GROUP_SHOTS}/{shot.shot_id}"), shot, text)
        return path

    def write(self, path: str | Path) -> Path:
        """The observation file itself, when nothing in it needs a mesh to be
        placed: every position absolute, no fibre, not geographic. It is then
        what make_observation would write, without the run's config."""
        needs = [s.name for s in self.stations.values() if self._datum_of(s.datum) != "absolute"]
        needs += [f"source of shot {sh.shot_id}" for sh in self.shots.values()
                  for src in sh.sources
                  if isinstance(src.position, tuple) and isinstance(src.position[0], str)
                  or self._datum_of(src.datum) != "absolute"]
        if self.fibres or self.geographic or needs:
            raise ValueError("this description needs a mesh to be placed (fibres, a "
                             "geographic file, or datums: " + ", ".join(needs[:5])
                             + "); build() it with make_observation")
        path = self.write_input(path)
        text = h5py.string_dtype("utf-8")
        names = list(self.stations)
        row_of = {n: i for i, n in enumerate(names)}
        with h5py.File(path, "r+") as f:
            r = f.create_group(S.GROUP_RECEIVERS)
            r.create_dataset(S.DATASET_NAME, data=np.array(names, dtype=object), dtype=text)
            r.create_dataset(S.DATASET_CHANNEL, data=np.zeros(len(names), np.int64))
            r.create_dataset(S.DATASET_POSITION, data=np.array(
                [self.stations[n].position for n in names], float).reshape(-1, self.dim))
            r.create_dataset(S.DATASET_KIND, data=np.array([S.KIND_STATION] * len(names),
                                                           dtype=object), dtype=text)
            d = r.create_group(S.GROUP_DAS)
            d.create_dataset(S.DATASET_ROW, data=np.zeros(0, np.int64))
            d.create_dataset(S.DATASET_GAUGE_PTR, data=np.zeros(1, np.int64))
            for k in (S.DATASET_GAUGE_POINTS, S.DATASET_GAUGE_WEIGHTS, S.DATASET_DIRECTION):
                d.create_dataset(k, data=np.zeros((0, self.dim)))
            for k in (S.DATASET_ARC_LENGTH, S.DATASET_GAUGE_LENGTH,
                      S.DATASET_GAUGE_LENGTH_NOMINAL, S.DATASET_GAUGE_OFFSET):
                d.create_dataset(k, data=np.zeros(0))
            for shot in f[S.GROUP_SHOTS].values():
                for src in shot[S.GROUP_SOURCES].values():
                    src.attrs[S.ATTR_PLACED_POSITION] = src[S.DATASET_POSITION][...]
                for kg in shot.get(S.GROUP_DATA, {}).values():
                    kg.create_dataset(S.DATASET_ROW, data=np.array(
                        [row_of[n.decode()] for n in kg[S.DATASET_NAME][...]], np.int64))
                if S.GROUP_CC in shot:
                    cg = shot[S.GROUP_CC]
                    for side in ("a", "b"):
                        cg.create_dataset(f"{side}_row", data=np.array(
                            [row_of[n.decode()] for n in cg[f"{side}_name"][...]], np.int64))
                        cg.create_dataset(f"{side}_comp", data=np.array(
                            [S.COMPONENTS.index(x.decode()) if x.decode() in S.COMPONENTS else 0
                             for x in cg[f"{side}_sub"][...]], np.int64))
        return path

    def build(self, out: str | Path, config: str | Path, *,
              tool: str = "make_observation", launcher: Sequence[str] = ()) -> Path:
        """Write the input and run make_observation on it: the observation file."""
        out = Path(out)
        exe = shutil.which(tool) or tool
        with tempfile.TemporaryDirectory(dir=out.parent if out.parent.exists() else None) as d:
            raw = self.write_input(Path(d) / "input.h5")
            r = subprocess.run([*launcher, exe, "--config", str(config), "--in", str(raw),
                                "--out", str(out)], capture_output=True, text=True,
                               env=dict(os.environ))
        if r.returncode != 0:
            raise RuntimeError(f"make_observation failed:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}")
        return out

    # --- internals -----------------------------------------------------------

    def _new_name(self, name: str) -> None:
        if not name or ":" in name or "/" in name:
            raise ValueError(f"receiver name {name!r}: non-empty, without ':' or '/'")
        if name in self.stations or name in self.fibres:
            raise ValueError(f"receiver name {name!r} is used twice")

    def _datum_of(self, datum) -> str:
        return datum if datum else ("surface" if self.geographic else "absolute")

    def _datums(self, datum, n: int, what: str) -> list[str]:
        d = [self._datum_of(datum)] * n if (datum is None or isinstance(datum, str)) else list(datum)
        # On a globe a depth is below a boundary of the mesh -- the free surface
        # unless another is named (a seafloor, the Moho, a boundary set).
        ok = (lambda x: bool(x) and x != "absolute") if self.geographic else (lambda x: x in S.DATUMS)
        if len(d) != n or not all(ok(x) for x in d):
            raise ValueError(f"{what}: datum must be "
                             + ("a boundary (not absolute)" if self.geographic else f"one of {S.DATUMS}")
                             + f", or one per point ({n})")
        return d

    def _point(self, p, what: str) -> np.ndarray:
        a = np.asarray(p, float)
        if a.shape != (self.dim,) or not np.all(np.isfinite(a)):
            raise ValueError(f"{what}: a point of {self.dim} finite numbers, got {p!r}")
        return a

    def _check(self) -> None:
        for s in self.stations.values():
            self._point(s.position, f"station '{s.name}'")
            self._datums(s.datum, 1, f"station '{s.name}'")
        for fib in self.fibres.values():
            self._check_fibre(fib)
        if not self.shots:
            raise ValueError("no shot")
        for shot in self.shots.values():
            for k, src in enumerate(shot.sources):
                self._check_source(shot, k, src)
            for (name, key), (d, w) in shot.data.items():
                self._expand(shot, name, key, d, w)
            for pairs, cc, first_lag, w in shot.cc:
                self._check_cc(shot, pairs, cc, first_lag, w)
            self._check_cc_noise(shot)

    def _check_fibre(self, fib: Fibre) -> None:
        what = f"fibre '{fib.name}'"
        if self.geographic:
            raise ValueError(f"{what}: DAS is not supported on a geographic (global or "
                             "regional) run; a fibre is laid out in a box's x/y/z only")
        if (fib.path is None) == (fib.channels is None):
            raise ValueError(f"{what}: give exactly one of path= and channels=")
        pts = fib.path if fib.path is not None else fib.channels
        if len(pts) < 2:
            raise ValueError(f"{what}: two or more points")
        for i, p in enumerate(pts):
            self._point(p, f"{what} point {i + 1}")
        self._datums(fib.datum, len(pts), what)
        if fib.gauge_length <= 0 or fib.gauge_anchor not in S.GAUGE_ANCHORS:
            raise ValueError(f"{what}: gauge_length > 0, gauge_anchor in {S.GAUGE_ANCHORS}")
        if fib.pulse_length < 0 or int(fib.spatial_average) < 1 \
                or (fib.average_spacing is not None and fib.average_spacing <= 0):
            raise ValueError(f"{what}: pulse_length >= 0, spatial_average >= 1 and "
                             "average_spacing > 0")
        if int(fib.spatial_average) > 1 and fib.path is None and fib.average_spacing is None:
            raise ValueError(f"{what}: a moving average over channels= needs average_spacing;"
                             " a fibre given by its channels has no channel_spacing")
        if fib.path is not None:
            if not fib.channel_spacing or fib.channel_spacing <= 0 or not fib.n_channels \
                    or fib.n_channels < 1 or fib.first_channel_at < 0:
                raise ValueError(f"{what}: a path needs channel_spacing > 0, n_channels >= 1"
                                 " and first_channel_at >= 0")
        elif fib.channel_spacing is not None or fib.n_channels is not None:
            raise ValueError(f"{what}: channel_spacing and n_channels belong to a path; "
                             "channels= gives each channel's position")
        if fib.origin is not None:
            self._point(fib.origin, f"{what} origin")
            self._datums(fib.origin_datum, 1, f"{what} origin")

    def _check_source(self, shot: Shot, k: int, src: _Source) -> None:
        what = f"shot {shot.shot_id} source {k + 1}"
        if isinstance(src.position, tuple) and len(src.position) == 2 \
                and isinstance(src.position[0], str):
            name, ch = src.position
            if name not in self.fibres or not 1 <= int(ch) <= self.fibres[name].count:
                raise ValueError(f"{what}: no channel {ch} on a fibre '{name}'")
        else:
            self._point(src.position, what)
            self._datums(src.datum, 1, what)
        if src.type == "force":
            self._point(src.f, f"{what} f")
        if src.type == "moment_tensor":
            if (src.m is None) == (src.m_rtp is None):
                raise ValueError(f"{what}: give one of m and m_rtp")
            if src.m_rtp is not None and (not self.geographic or np.asarray(src.m_rtp).shape != (6,)):
                raise ValueError(f"{what}: m_rtp is a geographic file's, six components")
            if src.m is not None and np.asarray(src.m, float).shape != ((6,) if self.dim == 3 else (3,)):
                raise ValueError(f"{what}: m has {6 if self.dim == 3 else 3} components")
        dt = self.dt if src.stf_dt is None else float(src.stf_dt)
        t0 = self.t0 if src.stf_t0 is None else float(src.stf_t0)
        stf = np.asarray(src.stf, float)
        if stf.ndim != 1 or not np.all(np.isfinite(stf)) or dt <= 0:
            raise ValueError(f"{what}: stf is a 1-D finite array on a positive stf_dt")
        end, need = t0 + (stf.size - 1) * dt, self.t0 + (self.n - 1) * self.dt
        peak0 = float(np.abs(stf).max()) if stf.size else 0.0
        if end < need - 1e-9 * self.dt and peak0 > 0 and abs(stf[-1]) > 1e-3 * peak0:
            warnings.warn(f"{what}: the stf ends at {end} s, before the record's end {need} s, "
                          "where it is not zero; it is taken as zero after its samples",
                          stacklevel=3)
        # A run applies no forcing at its first two samples: a source still
        # live there is cut.
        head = [stf[i] for i in np.rint((self.t0 + np.arange(2) * self.dt - t0) / dt).astype(int)
                if 0 <= i < stf.size]
        peak = float(np.abs(stf).max())
        if head and peak > 0 and max(abs(h) for h in head) > 1e-6 * peak:
            warnings.warn(f"{what}: the stf is {max(abs(h) for h in head) / peak:.1e} of its peak "
                          f"at the record's first samples ({self.t0} s), where a run injects "
                          "nothing; start the record earlier or the wavelet later",
                          stacklevel=3)

    def _expand(self, shot: Shot, name: str, key: str, d, w) -> tuple[np.ndarray, np.ndarray]:
        what = f"shot {shot.shot_id}: {key} of '{name}'"
        if (name, key) in shot.zne:
            if self.dim != 3 or key not in S.VECTOR_KEYS:
                raise ValueError(f"{what}: zne is a 3-component record on a globe or a chunk "
                                 "of one (a box's is turned with zne_to_xyz)")
        if name in self.stations:
            if key not in S.STATION_KEYS:
                raise ValueError(f"{what}: a station records {S.STATION_KEYS}")
            shape = (self.dim, self.n) if key in S.VECTOR_KEYS else (self.n,)
        elif name in self.fibres:
            if key not in S.FIBRE_KEYS:
                raise ValueError(f"{what}: a fibre records {S.FIBRE_KEYS}")
            shape = (self.fibres[name].count, self.n)
            other = [k for k in S.FIBRE_KEYS if k != key and (name, k) in shot.data]
            if other:
                raise ValueError(f"{what}: a fibre takes one of {S.FIBRE_KEYS} per shot")
        else:
            raise ValueError(f"{what}: no station or fibre of that name")
        d = np.asarray(d, float)
        if d.shape != shape or not np.all(np.isfinite(d)):
            raise ValueError(f"{what}: finite data of shape {shape}, got {d.shape}")
        if w is None:
            w = np.ones(shape)
        else:
            w = np.asarray(w, float)
            lead = shape[0]
            if w.ndim == 0:
                w = np.full(shape, float(w))
            elif w.shape == (lead,) and len(shape) == 2:
                w = np.repeat(w[:, None], shape[1], axis=1)
            elif w.shape != shape:
                raise ValueError(f"{what}: weight is a number, one per "
                                 f"{'component' if name in self.stations else 'channel'}"
                                 f" ({lead}), or of shape {shape}")
            if np.any(w < 0) or not np.all(np.isfinite(w)):
                raise ValueError(f"{what}: weights are finite and not negative")
        return d, w

    def _ref(self, shot: Shot, r, what: str) -> tuple[str, str, str]:
        if not isinstance(r, tuple) or len(r) != 3:
            raise ValueError(f"{what}: a record is (name, key, sub), got {r!r}")
        name, key, sub = r
        if name in self.stations:
            if key in S.VECTOR_KEYS:
                if sub not in S.COMPONENTS[:self.dim]:
                    raise ValueError(f"{what}: {r!r} needs a component in {S.COMPONENTS[:self.dim]}")
                return name, key, sub
            if key == S.KEY_PS and sub is None:
                return name, key, ""
        elif name in self.fibres and key in S.FIBRE_KEYS:
            if isinstance(sub, (int, np.integer)) and 1 <= sub <= self.fibres[name].count:
                return name, key, str(int(sub))
        raise ValueError(f"{what}: {r!r} is not a record of a registered receiver")

    def _check_cc(self, shot: Shot, pairs, cc, first_lag: float, w) -> None:
        what = f"shot {shot.shot_id} cc"
        if not pairs or cc.ndim != 2 or cc.shape[0] != len(pairs) or not np.all(np.isfinite(cc)):
            raise ValueError(f"{what}: cc is finite, (number of pairs, n_lag)")
        for a, b in pairs:
            self._ref(shot, a, what), self._ref(shot, b, what)
        span = (self.n - 1) * self.dt
        last = first_lag + (cc.shape[1] - 1) * self.dt
        if first_lag < -span - 1e-9 * self.dt or last > span + 1e-9 * self.dt:
            raise ValueError(f"{what}: lags [{first_lag}, {last}] s outside +-{span} s")
        lag0 = first_lag / self.dt
        if abs(lag0 - round(lag0)) > 1e-6:
            raise ValueError(f"{what}: first_lag {first_lag} is not a multiple of dt")
        if w is not None:
            w = np.asarray(w, float)
            if not (w.ndim == 0 or w.shape == (len(pairs),) or w.shape == cc.shape):
                raise ValueError(f"{what}: weight is a number, one per pair, or as cc")

    def _check_cc_noise(self, shot: Shot) -> None:
        what = f"shot {shot.shot_id} cc noise"
        given = [n for n in shot.cc_noise if n is not None]
        if not given:
            return
        if len(given) != len(shot.cc_noise):
            raise ValueError(f"{what}: give a noise model with every add_cc of the shot, or none")
        nf = {n[0].shape[1] if n[0].ndim == 2 else -1 for n in given}
        dfs = {n[1] for n in given}
        jit = {repr(n[2]) for n in given}
        if len(nf) != 1 or -1 in nf or len(dfs) != 1 or len(jit) != 1:
            raise ValueError(f"{what}: one frequency axis (n_freq, noise_df) and one jitter "
                             "for all the shot's pairs")
        df = dfs.pop()
        if df is None or not df > 0:
            raise ValueError(f"{what}: noise_df > 0")
        for (pairs, _, _, _), (psd, _, _) in zip(shot.cc, given):
            if psd.shape[0] != len(pairs) or np.any(psd < 0) or not np.all(np.isfinite(psd)):
                raise ValueError(f"{what}: noise_psd is finite, not negative, a row per pair")
            if np.any(~np.any(psd > 0, axis=1)):
                raise ValueError(f"{what}: a pair whose noise_psd is 0 at every frequency")
        j = given[0][2]
        if j is not None:
            var, width, band = j
            if not (var >= 0 and width > 0 and 0 <= band[0] < band[1]):
                raise ValueError(f"{what}: jitter is (variance >= 0, width > 0, "
                                 "(fmin, fmax) with 0 <= fmin < fmax)")

    def _write_fibre(self, g: h5py.Group, fib: Fibre, text) -> None:
        pts = np.asarray(fib.path if fib.path is not None else fib.channels, float)
        g.create_dataset(S.DATASET_PATH if fib.path is not None else S.DATASET_CHANNELS,
                         data=pts)
        g.create_dataset(S.DATASET_DATUM, data=np.array(
            self._datums(fib.datum, len(pts), fib.name), dtype=object), dtype=text)
        g.attrs[S.ATTR_GAUGE_LENGTH] = float(fib.gauge_length)
        g.attrs[S.ATTR_GAUGE_ANCHOR] = fib.gauge_anchor
        if fib.path is not None:
            g.attrs[S.ATTR_CHANNEL_SPACING] = float(fib.channel_spacing)
            g.attrs[S.ATTR_N_CHANNELS] = np.int64(fib.n_channels)
            g.attrs[S.ATTR_FIRST_CHANNEL_AT] = float(fib.first_channel_at)
        if fib.origin is not None:
            g.create_dataset(S.DATASET_ORIGIN, data=np.asarray(fib.origin, float))
            g.attrs[S.ATTR_ORIGIN_DATUM] = self._datum_of(fib.origin_datum)
        if fib.pulse_length > 0:
            g.attrs[S.ATTR_PULSE_LENGTH] = float(fib.pulse_length)
        if int(fib.spatial_average) > 1:
            g.attrs[S.ATTR_SPATIAL_AVERAGE] = np.int64(fib.spatial_average)
            g.attrs[S.ATTR_AVERAGE_SPACING] = float(
                fib.average_spacing if fib.average_spacing is not None else fib.channel_spacing)

    def _write_shot(self, g: h5py.Group, shot: Shot, text) -> None:
        for k, src in enumerate(shot.sources):
            sg = g.create_group(f"{S.GROUP_SOURCES}/{k + 1}")
            sg.attrs[S.ATTR_TYPE] = src.type
            if isinstance(src.position, tuple) and isinstance(src.position[0], str):
                sg.attrs[S.ATTR_CHANNEL] = f"{src.position[0]}:{int(src.position[1])}"
            else:
                sg.create_dataset(S.DATASET_POSITION, data=np.asarray(src.position, float))
                sg.attrs[S.ATTR_DATUM] = self._datum_of(src.datum)
            if src.f is not None:
                sg.create_dataset(S.DATASET_F, data=np.asarray(src.f, float))
            if src.m is not None:
                sg.create_dataset(S.DATASET_M, data=np.asarray(src.m, float))
            if src.m_rtp is not None:
                sg.create_dataset(S.DATASET_M_RTP, data=np.asarray(src.m_rtp, float))
            sg.create_dataset(S.DATASET_STF, data=np.asarray(src.stf, float))
            sg.attrs[S.ATTR_STF_DT] = self.dt if src.stf_dt is None else float(src.stf_dt)
            sg.attrs[S.ATTR_STF_T0] = self.t0 if src.stf_t0 is None else float(src.stf_t0)
        keys = sorted({key for _, key in shot.data})
        for key in keys:
            names, chans, ds, ws, zne = [], [], [], [], []
            for (name, k2), (d, w) in shot.data.items():
                if k2 != key:
                    continue
                d, w = self._expand(shot, name, key, d, w)
                rows = d.shape[0] if name in self.fibres else 1
                names += [name] * rows
                chans += list(range(1, rows + 1)) if name in self.fibres else [0]
                zne += [int((name, key) in shot.zne)] * rows
                ds.append(d if name in self.fibres else d[None])
                ws.append(w if name in self.fibres else w[None])
            dg = g.create_group(f"{S.GROUP_DATA}/{key}")
            dg.create_dataset(S.DATASET_NAME, data=np.array(names, dtype=object), dtype=text)
            dg.create_dataset(S.DATASET_CHANNEL, data=np.asarray(chans, np.int64))
            dg.create_dataset(S.DATASET_DATA, data=np.concatenate(ds).astype(np.float32))
            dg.create_dataset(S.DATASET_WEIGHT, data=np.concatenate(ws).astype(np.float32))
            if any(zne):
                dg.create_dataset(S.DATASET_ZNE, data=np.asarray(zne, np.int8))
        if shot.cc:
            refs = {k: [] for k in S.CC_REF_FIELDS}
            ccs, ws, first = [], [], {c[2] for c in shot.cc}
            if len(first) != 1 or len({c[1].shape[1] for c in shot.cc}) != 1:
                raise ValueError(f"shot {shot.shot_id}: every add_cc of a shot takes the same lags")
            for pairs, cc, _, w in shot.cc:
                for a, b in pairs:
                    for side, r in (("a", a), ("b", b)):
                        n, k, s = self._ref(shot, r, "cc")
                        refs[f"{side}_name"].append(n)
                        refs[f"{side}_key"].append(k)
                        refs[f"{side}_sub"].append(s)
                ccs.append(cc)
                w = np.ones(cc.shape) if w is None else np.asarray(w, float)
                ws.append(np.broadcast_to(w if w.ndim != 1 else w[:, None], cc.shape))
            cg = g.create_group(S.GROUP_CC)
            for k, v in refs.items():
                cg.create_dataset(k, data=np.array(v, dtype=object), dtype=text)
            cg.create_dataset(S.DATASET_CC, data=np.concatenate(ccs).astype(np.float32))
            cg.create_dataset(S.DATASET_WEIGHT, data=np.concatenate(ws).astype(np.float32))
            cg.attrs[S.ATTR_FIRST_LAG] = first.pop()
            if shot.cc_noise and shot.cc_noise[0] is not None:
                cg.create_dataset(S.DATASET_NOISE_PSD_CC,
                                  data=np.concatenate([n[0] for n in shot.cc_noise]))
                cg.attrs[S.ATTR_NOISE_DF] = float(shot.cc_noise[0][1])
                if shot.cc_noise[0][2] is not None:
                    var, width, band = shot.cc_noise[0][2]
                    cg.attrs[S.ATTR_JITTER_VAR] = float(var)
                    cg.attrs[S.ATTR_JITTER_WIDTH] = float(width)
                    cg.attrs[S.ATTR_JITTER_BAND] = np.asarray(band, float)


@dataclass
class Records:
    """What an observation file (or a run's output) holds for one shot."""
    dt: float
    t0: float
    n_samples: int
    names: list[str]                 # the receivers table: station, or fibre
    channels: np.ndarray             # 0 for a station, k for fibre channel k
    positions: np.ndarray            # (N, dim), placed
    kinds: list[str]
    gauges: dict                     # row -> gauge_points, gauge_weights, direction, ...
    data: dict                       # (name, channel, key) -> array (n,) or (dim, n)

    def record(self, name: str, key: str, channel: int = 0) -> np.ndarray:
        return self.data[(name, int(channel), key)]

    def receivers(self) -> dict:
        """Every receiver by its record name -- a station's, "<fibre>:<k>" for a
        DAS channel -- with its placed position and, for a channel, its gauge
        (gauge_points, gauge_weights) and what describes it (direction,
        arc_length, gauge_length, gauge_length_nominal, gauge_offset)."""
        out = {}
        for i, (n, c) in enumerate(zip(self.names, self.channels)):
            entry = {"position": self.positions[i]}
            if i in self.gauges:
                entry.update(self.gauges[i])
            out[f"{n}:{int(c)}" if c else n] = entry
        return out

    def fibre(self, name: str, key: str) -> np.ndarray:
        """A fibre's records, (n_channels, n), in channel order."""
        ks = sorted(c for (n, c, k) in self.data if n == name and k == key)
        return np.stack([self.data[(name, c, key)] for c in ks])


def read_records(path: str | Path, shot_id: int = 0) -> Records:
    """The placed receivers and one shot's records of an observation file."""
    with h5py.File(str(path), "r") as f:
        r = f[S.GROUP_RECEIVERS]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in r[S.DATASET_NAME][...]]
        kinds = [k.decode() if isinstance(k, bytes) else str(k) for k in r[S.DATASET_KIND][...]]
        gauges = {}
        if S.GROUP_DAS in r:
            g = r[S.GROUP_DAS]
            ptr = g[S.DATASET_GAUGE_PTR][...]
            pts, w = g[S.DATASET_GAUGE_POINTS][...], g[S.DATASET_GAUGE_WEIGHTS][...]
            per = {k: g[k][...] for k in (S.DATASET_DIRECTION, S.DATASET_ARC_LENGTH,
                                          S.DATASET_GAUGE_LENGTH, S.DATASET_GAUGE_LENGTH_NOMINAL,
                                          S.DATASET_GAUGE_OFFSET) if k in g}
            for m, row in enumerate(g[S.DATASET_ROW][...]):
                gauges[int(row)] = {S.DATASET_GAUGE_POINTS: pts[ptr[m]:ptr[m + 1]],
                                    S.DATASET_GAUGE_WEIGHTS: w[ptr[m]:ptr[m + 1]],
                                    **{k: v[m] for k, v in per.items()}}
        data = {}
        shot = f[f"{S.GROUP_SHOTS}/{shot_id}"]
        for key, kg in shot.get(S.GROUP_DATA, {}).items():
            d = kg[S.DATASET_DATA][...]
            for i, (n, c) in enumerate(zip(kg[S.DATASET_NAME][...], kg[S.DATASET_CHANNEL][...])):
                n = n.decode() if isinstance(n, bytes) else str(n)
                data[(n, int(c), key)] = d[i]
        return Records(float(f.attrs[S.ATTR_DT]), float(f.attrs[S.ATTR_T0]),
                       int(f.attrs[S.ATTR_N_SAMPLES]), names, r[S.DATASET_CHANNEL][...],
                       r[S.DATASET_POSITION][...], kinds, gauges, data)


def merge_sides(paths: Sequence[str | Path], out: str | Path,
                sources_from: str | Path | None = None) -> Path:
    """One observation file from the per-side files of a coupled run (the
    solid's and the fluid's): their receivers in one table, each shot's
    records under their new rows, the sources of the first. The files share
    their grid, shots and sources, as a run's sides do.

    An inversion's synthetics carry no sources; `sources_from` names the
    observation file the run read, whose shots' sources are then copied in
    wherever a shot has none."""
    out = Path(out)
    text = h5py.string_dtype("utf-8")
    shutil.copyfile(paths[0], out)
    with h5py.File(out, "r+") as f:
        if sources_from is not None:
            with h5py.File(sources_from, "r") as g:
                for shot in f[S.GROUP_SHOTS]:
                    have = f[f"{S.GROUP_SHOTS}/{shot}"]
                    if S.GROUP_SOURCES in have:
                        continue
                    key = f"{S.GROUP_SHOTS}/{shot}/{S.GROUP_SOURCES}"
                    if key not in g:
                        raise ValueError(f"{sources_from}: shot {shot} has no sources")
                    g.copy(g[key], have, name=S.GROUP_SOURCES)
        for other in paths[1:]:
            with h5py.File(other, "r") as g:
                for a in (S.ATTR_DT, S.ATTR_T0, S.ATTR_N_SAMPLES, S.ATTR_SPACE_DIM):
                    if f.attrs[a] != g.attrs[a]:
                        raise ValueError(f"{other}: @{a} differs from {paths[0]}'s")
                r, q = f[S.GROUP_RECEIVERS], g[S.GROUP_RECEIVERS]
                offset = r[S.DATASET_NAME].shape[0]
                if S.DATASET_ROW in q.get(S.GROUP_DAS, {}) and len(q[S.GROUP_DAS][S.DATASET_ROW]):
                    raise ValueError(f"{other}: a second side with DAS channels")
                for k in (S.DATASET_NAME, S.DATASET_CHANNEL, S.DATASET_POSITION, S.DATASET_KIND):
                    joined = np.concatenate([r[k][...], q[k][...]])
                    del r[k]
                    r.create_dataset(k, data=joined, dtype=text if k in (S.DATASET_NAME,
                                                                       S.DATASET_KIND) else None)
                for k in (S.DATASET_NAME, S.DATASET_POSITION, S.DATASET_DATUM):
                    a_, b_ = f[f"{S.GROUP_INPUT}/{S.GROUP_STATIONS}/{k}"], \
                        g[f"{S.GROUP_INPUT}/{S.GROUP_STATIONS}/{k}"]
                    joined = np.concatenate([a_[...], b_[...]])
                    del f[f"{S.GROUP_INPUT}/{S.GROUP_STATIONS}/{k}"]
                    f[f"{S.GROUP_INPUT}/{S.GROUP_STATIONS}"].create_dataset(
                        k, data=joined, dtype=text if k != S.DATASET_POSITION else None)
                for shot in g[S.GROUP_SHOTS]:
                    src = g[f"{S.GROUP_SHOTS}/{shot}"].get(S.GROUP_DATA, {})
                    dst = f[f"{S.GROUP_SHOTS}/{shot}"].require_group(S.GROUP_DATA)
                    for key, kg in src.items():
                        if key in dst:
                            raise ValueError(f"{other}: shot {shot} {key} on both sides")
                        g.copy(kg, dst, name=key)
                        dst[key][S.DATASET_ROW][...] = kg[S.DATASET_ROW][...] + offset
    return out


def shot_ids(path: str | Path) -> list[int]:
    """The ids of an observation file's shots, ascending."""
    with h5py.File(str(path), "r") as f:
        if S.GROUP_SHOTS not in f:
            raise ValueError(f"{path}: no /{S.GROUP_SHOTS} (not an observation file)")
        bad = [k for k in f[S.GROUP_SHOTS] if not k.isdigit()]
        if bad:
            raise ValueError(f"{path}: shot key {bad[0]!r} is not a shot id")
        return sorted(int(k) for k in f[S.GROUP_SHOTS])


def is_placed(path: str | Path) -> bool:
    """Whether an observation file has been placed on a mesh (has /receivers)."""
    with h5py.File(str(path), "r") as f:
        return S.GROUP_RECEIVERS in f


def merge_shots(files: Sequence[str | Path], out: str | Path,
                ids: Sequence[int] | None = None) -> Path:
    """One observation file of several runs' single-shot outputs, the shot of
    `files[i]` under id `ids[i]` (default 0, 1, ...). Their receivers are
    joined by name and channel -- one row each, however many shots record it
    -- and each shot's records and pairs point at the joined rows."""
    files = [Path(p) for p in files]
    if not files:
        raise ValueError("merge_shots: no inputs")
    ids = list(range(len(files))) if ids is None else [int(i) for i in ids]
    if len(ids) != len(files) or len(set(ids)) != len(ids):
        raise ValueError("merge_shots: one distinct id per file")
    text = h5py.string_dtype("utf-8")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[tuple[str, int], int] = {}
    table = {k: [] for k in (S.DATASET_NAME, S.DATASET_CHANNEL, S.DATASET_POSITION,
                             S.DATASET_KIND)}
    das: dict[int, dict] = {}
    with h5py.File(out, "w") as fo:
        for n, (path, sid) in enumerate(zip(files, ids)):
            with h5py.File(path, "r") as fi:
                if n == 0:
                    for k, v in fi.attrs.items():
                        fo.attrs[k] = v
                    if S.GROUP_INPUT in fi:
                        fi.copy(fi[S.GROUP_INPUT], fo, name=S.GROUP_INPUT)
                for a in (S.ATTR_DT, S.ATTR_T0, S.ATTR_N_SAMPLES, S.ATTR_SPACE_DIM):
                    if fi.attrs[a] != fo.attrs[a]:
                        raise ValueError(f"{path}: @{a} differs from {files[0]}'s")
                r = fi[S.GROUP_RECEIVERS]
                names = [x.decode() for x in r[S.DATASET_NAME][...]]
                chans = r[S.DATASET_CHANNEL][...]
                pos = r[S.DATASET_POSITION][...]
                kinds = [x.decode() for x in r[S.DATASET_KIND][...]]
                gauges = {}
                if S.GROUP_DAS in r and len(r[S.GROUP_DAS][S.DATASET_ROW]):
                    g = r[S.GROUP_DAS]
                    ptr = g[S.DATASET_GAUGE_PTR][...]
                    for m, row in enumerate(g[S.DATASET_ROW][...]):
                        gauges[int(row)] = {k: (g[k][ptr[m]:ptr[m + 1]] if k in (
                            S.DATASET_GAUGE_POINTS, S.DATASET_GAUGE_WEIGHTS) else g[k][m])
                            for k in g if k not in (S.DATASET_ROW, S.DATASET_GAUGE_PTR)}
                remap = np.zeros(len(names), np.int64)
                for i, key in enumerate(zip(names, (int(c) for c in chans))):
                    if key not in rows:
                        rows[key] = len(table[S.DATASET_NAME])
                        table[S.DATASET_NAME].append(key[0])
                        table[S.DATASET_CHANNEL].append(key[1])
                        table[S.DATASET_POSITION].append(pos[i])
                        table[S.DATASET_KIND].append(kinds[i])
                        if i in gauges:
                            das[rows[key]] = gauges[i]
                    remap[i] = rows[key]
                (src_shot,) = list(fi[S.GROUP_SHOTS])
                fi.copy(fi[f"{S.GROUP_SHOTS}/{src_shot}"], fo, name=f"{S.GROUP_SHOTS}/{sid}")
                shot = fo[f"{S.GROUP_SHOTS}/{sid}"]
                for kg in shot.get(S.GROUP_DATA, {}).values():
                    kg[S.DATASET_ROW][...] = remap[kg[S.DATASET_ROW][...]]
                if S.GROUP_CC in shot:
                    for side in ("a", "b"):
                        shot[S.GROUP_CC][f"{side}_row"][...] = remap[shot[S.GROUP_CC][f"{side}_row"][...]]
        r = fo.create_group(S.GROUP_RECEIVERS)
        for k, v in table.items():
            r.create_dataset(k, data=np.array(v, dtype=object) if k in (S.DATASET_NAME, S.DATASET_KIND)
                             else np.asarray(v), dtype=text if k in (S.DATASET_NAME, S.DATASET_KIND)
                             else None)
        g = r.create_group(S.GROUP_DAS)
        order = sorted(das)
        g.create_dataset(S.DATASET_ROW, data=np.asarray(order, np.int64))
        ptr = np.cumsum([0] + [len(das[m][S.DATASET_GAUGE_POINTS]) for m in order]).astype(np.int64)
        g.create_dataset(S.DATASET_GAUGE_PTR, data=ptr)
        dim = int(fo.attrs[S.ATTR_SPACE_DIM])
        for k in (S.DATASET_GAUGE_POINTS, S.DATASET_GAUGE_WEIGHTS):
            g.create_dataset(k, data=np.concatenate([das[m][k] for m in order]) if order
                             else np.zeros((0, dim)))
        for k in (S.DATASET_DIRECTION,):
            g.create_dataset(k, data=np.asarray([das[m][k] for m in order]).reshape(-1, dim))
        for k in (S.DATASET_ARC_LENGTH, S.DATASET_GAUGE_LENGTH, S.DATASET_GAUGE_LENGTH_NOMINAL,
                  S.DATASET_GAUGE_OFFSET):
            g.create_dataset(k, data=np.asarray([das[m][k] for m in order], float))
    return out
