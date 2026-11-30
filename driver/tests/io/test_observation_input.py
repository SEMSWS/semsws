# SPDX-License-Identifier: GPL-3.0-or-later
"""The observation description: what write_input writes, and what it refuses."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from semsws_driver.io import observation_schema as S
from semsws_driver.io.observation import (
    Fibre, Observation, Source, Station, pairs_against, zne_to_xyz,
)

DT, NT = 1.0e-3, 50


def _obs() -> Observation:
    obs = Observation(dt=DT, n_samples=NT, space_dim=2, t0=-0.01)
    obs.add_station(Station("G01", (450.0, 0.0), datum="surface"))
    obs.add_station(Station("H01", (450.0, 5.0), datum="seafloor"))
    obs.add_fibre(Fibre("F", path=[[100.0, 0.0], [900.0, 0.0]], datum="surface",
                        channel_spacing=10.0, n_channels=4, gauge_length=20.0))
    obs.add_fibre(Fibre("W", channels=[[0.0, 0.0], [0.0, -10.0], [0.0, -25.0]],
                        origin=(500.0, 0.0), origin_datum="ground", gauge_length=5.0))
    return obs


def _shot(obs: Observation):
    shot = obs.add_shot(3, [Source.force((300.0, -20.0), f=(0.0, -1.0), stf=np.ones(NT),
                                         datum="surface"),
                            Source.pressure(("F", 2), stf=np.ones(NT))])
    return shot


def test_the_input_holds_the_description_and_the_data(tmp_path):
    obs = _obs()
    shot = _shot(obs)
    v = np.arange(2 * NT, dtype=float).reshape(2, NT)
    shot.add_data("G01", "VEL", v, weight=[1.0, 0.0])
    shot.add_data("F", "DAS_RATE", np.ones((4, NT)), weight=0.5)
    shot.add_data("W", "DAS_RATE", np.zeros((3, NT)))
    path = obs.write_input(tmp_path / "in.h5")
    with h5py.File(path, "r") as f:
        assert f.attrs[S.ATTR_FORMAT_VERSION] == S.FORMAT_VERSION
        assert f.attrs[S.ATTR_T0] == -0.01
        st = f["input/stations"]
        assert [n.decode() for n in st["name"][...]] == ["G01", "H01"]
        assert [d.decode() for d in st["datum"][...]] == ["surface", "seafloor"]
        fib = f["input/fibres/F"]
        assert fib.attrs[S.ATTR_N_CHANNELS] == 4 and "path" in fib
        w = f["input/fibres/W"]
        assert "channels" in w and w.attrs[S.ATTR_ORIGIN_DATUM] == "ground"
        src = f["shots/3/sources/2"]
        assert src.attrs[S.ATTR_CHANNEL] == "F:2" and "position" not in src
        vel = f["shots/3/data/VEL"]
        np.testing.assert_array_equal(vel["data"][0], v)
        np.testing.assert_array_equal(vel["weight"][0, 1], 0.0)
        das = f["shots/3/data/DAS_RATE"]
        assert [n.decode() for n in das["name"][...]] == ["F"] * 4 + ["W"] * 3
        assert list(das["channel"][...]) == [1, 2, 3, 4, 1, 2, 3]
        assert np.all(das["weight"][:4] == 0.5) and np.all(das["weight"][4:] == 1.0)


def test_cc_records_are_written_by_reference(tmp_path):
    obs = _obs()
    shot = _shot(obs)
    pairs = pairs_against(("F", "DAS_RATE", 1), [("F", "DAS_RATE", k) for k in (1, 3)])
    pairs.append((("G01", "VEL", "y"), ("H01", "PS", None)))
    shot.add_cc(pairs, np.zeros((3, 21)), first_lag=-10 * DT, weight=[1.0, 2.0, 3.0])
    with h5py.File(obs.write_input(tmp_path / "in.h5"), "r") as f:
        cc = f["shots/3/cc"]
        assert [s.decode() for s in cc["a_sub"][...]] == ["1", "1", "y"]
        assert [s.decode() for s in cc["b_key"][...]] == ["DAS_RATE", "DAS_RATE", "PS"]
        assert cc.attrs[S.ATTR_FIRST_LAG] == pytest.approx(-10 * DT)
        np.testing.assert_array_equal(cc["weight"][:, 0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("change, words", [
    (lambda o, s: s.add_data("G01", "DAS_RATE", np.zeros((1, NT))), "a station records"),
    (lambda o, s: s.add_data("F", "DAS_RATE", np.zeros((3, NT))), r"shape \(4, 50\)"),
    (lambda o, s: s.add_data("X", "VEL", np.zeros((2, NT))), "no station or fibre"),
    (lambda o, s: s.add_data("G01", "VEL", np.full((2, NT), np.nan)), "finite data"),
    (lambda o, s: s.add_cc([(("F", "DAS_RATE", 9), ("F", "DAS_RATE", 1))],
                           np.zeros((1, 3)), 0.0), "not a record"),
    (lambda o, s: s.add_cc([(("G01", "VEL", "z"), ("F", "DAS_RATE", 1))],
                           np.zeros((1, 3)), 0.0), "needs a component"),
    (lambda o, s: s.add_cc([(("H01", "PS", None), ("F", "DAS_RATE", 1))],
                           np.zeros((1, 3)), 0.0005), "not a multiple of dt"),
    (lambda o, s: o.add_fibre(Fibre("Q", path=[[0, 0], [1, 0]], gauge_length=1.0)),
     "a path needs channel_spacing"),
    (lambda o, s: o.add_station(Station("S", (0.0, 0.0), datum="sea"))
     , "datum must be one of"),
])
def test_the_input_refuses_what_cannot_be_placed(tmp_path, change, words):
    obs = _obs()
    shot = _shot(obs)
    change(obs, shot)
    with pytest.raises(ValueError, match=words):
        obs.write_input(tmp_path / "in.h5")


def test_a_short_stf_live_at_its_end_is_warned_about(tmp_path):
    """The run takes it as zero after its samples, which is right only when
    it has died away there."""
    obs = _obs()
    obs.add_shot(0, [Source.force((0.0, 0.0), f=(0.0, 1.0), stf=np.ones(NT - 1))])
    with pytest.warns(UserWarning, match="before the record's end"):
        obs.write_input(tmp_path / "in.h5")


def test_zne_turns_to_the_mesh_axes():
    up, north, east = 1.0, 2.0, 3.0
    d = np.array([[up], [north], [east]])
    np.testing.assert_allclose(zne_to_xyz(d, 90.0)[:, 0], [east, -north, up], atol=1e-12)
    np.testing.assert_allclose(zne_to_xyz(d, 0.0)[:, 0], [north, east, up], atol=1e-12)
    assert zne_to_xyz(np.zeros((5, 3, 7)), 30.0).shape == (5, 3, 7)


def test_a_source_live_at_the_record_start_is_warned_about(tmp_path):
    obs = _obs()
    obs.add_shot(0, [Source.force((0.0, 0.0), f=(0.0, 1.0), stf=np.ones(NT))])
    with pytest.warns(UserWarning, match="injects nothing"):
        obs.write_input(tmp_path / "a.h5")
    quiet = _obs()
    stf = np.zeros(NT)
    stf[10:20] = 1.0
    quiet.add_shot(0, [Source.force((0.0, 0.0), f=(0.0, 1.0), stf=stf)])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet.write_input(tmp_path / "b.h5")


def test_an_absolute_description_is_written_placed(tmp_path):
    from semsws_driver.io.observation import read_records
    obs = Observation(dt=DT, n_samples=NT, space_dim=2)
    obs.add_station(Station("A", (1.0, 2.0)))
    obs.add_station(Station("B", (3.0, 4.0)))
    shot = obs.add_shot(0, [Source.pressure((5.0, 6.0), stf=np.zeros(NT))])
    shot.add_data("B", "PS", np.arange(NT, dtype=float))
    shot.add_cc([(("A", "VEL", "y"), ("B", "PS", None))], np.zeros((1, 3)), first_lag=-DT)
    rec = read_records(obs.write(tmp_path / "o.h5"))
    np.testing.assert_array_equal(rec.positions, [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(rec.record("B", "PS"), np.arange(NT))
    with h5py.File(tmp_path / "o.h5", "r") as f:
        assert list(f["shots/0/cc/a_comp"][...]) == [1] and list(f["shots/0/cc/b_row"][...]) == [1]
        np.testing.assert_array_equal(f["shots/0/sources/1"].attrs["placed_position"], [5.0, 6.0])
    with pytest.raises(ValueError, match="needs a mesh"):
        _obs().write(tmp_path / "x.h5")


def test_shots_merge_into_one_table(tmp_path):
    from semsws_driver.io.observation import merge_shots, read_records, shot_ids
    files = []
    for k, names in enumerate((["A", "B"], ["B", "C"])):
        obs = Observation(dt=DT, n_samples=NT, space_dim=2)
        for n in names:
            obs.add_station(Station(n, ({"A": 1.0, "B": 2.0, "C": 3.0}[n], 0.0)))
        shot = obs.add_shot(0, [Source.pressure((0.0, 0.0), stf=np.zeros(NT))])
        for n in names:
            shot.add_data(n, "PS", np.full(NT, 10.0 * k + ord(n)))
        files.append(obs.write(tmp_path / f"s{k}.h5"))
    out = merge_shots(files, tmp_path / "all.h5", ids=[4, 9])
    assert shot_ids(out) == [4, 9]
    r4, r9 = read_records(out, 4), read_records(out, 9)
    assert r4.names == ["A", "B", "C"]
    np.testing.assert_array_equal(r4.record("B", "PS"), np.full(NT, ord("B")))
    np.testing.assert_array_equal(r9.record("C", "PS"), np.full(NT, 10.0 + ord("C")))
    with h5py.File(out, "r") as f:
        assert list(f["shots/9/data/PS/row"][...]) == [1, 2]


def test_a_cc_noise_model_is_written_with_the_pairs(tmp_path):
    from semsws_driver.io.observation import Observation, Source, Station
    import h5py
    obs = Observation(dt=1e-3, n_samples=10, space_dim=2)
    for n, x in (("A", 0.0), ("B", 5.0), ("C", 9.0)):
        obs.add_station(Station(n, (x, 0.0)))
    shot = obs.add_shot(0, [Source.pressure((1.0, 0.0), np.zeros(10))])
    psd = np.ones((1, 6))
    for b in ("B", "C"):
        shot.add_cc([(("A", "PS", None), (b, "PS", None))], np.zeros((1, 19)), -9e-3,
                    noise_psd=psd, noise_df=50.0, jitter=(1e-4, 5.0, (20.0, 200.0)))
    path = obs.write(tmp_path / "o.h5")
    with h5py.File(path) as f:
        g = f["shots/0/cc"]
        assert g["noise_psd_CC"].shape == (2, 6) and g.attrs["noise_df"] == 50.0
        assert list(g.attrs["jitter_band"]) == [20.0, 200.0]
    # all or none, one frequency axis
    shot.add_cc([(("B", "PS", None), ("C", "PS", None))], np.zeros((1, 19)), -9e-3)
    with pytest.raises(ValueError, match="every add_cc"):
        obs.write(tmp_path / "p.h5")


def test_merged_sides_take_their_sources_from_the_file_the_run_read(tmp_path):
    """An inversion's per-side synthetics carry no sources: merge_sides copies
    them from the observation file the run read."""
    from semsws_driver.io.observation import merge_sides
    sides = []
    for name, x, key, shape in (("S", 1.0, "VEL", (2, NT)), ("F", 2.0, "PS", NT)):
        obs = Observation(dt=DT, n_samples=NT, space_dim=2)
        obs.add_station(Station(name, (x, 0.0)))
        shot = obs.add_shot(0, [Source.pressure((0.0, 0.0), stf=np.zeros(NT))])
        shot.add_data(name, key, np.full(shape, x))
        sides.append(obs.write(tmp_path / f"{name}.h5"))
    read = tmp_path / "read.h5"
    import shutil
    shutil.copyfile(sides[0], read)
    for p in sides:                       # as an inversion writes them
        with h5py.File(p, "r+") as f:
            del f["shots/0/sources"]
    out = merge_sides(sides, tmp_path / "joined.h5", sources_from=read)
    with h5py.File(out, "r") as f:
        assert "sources" in f["shots/0"]
        np.testing.assert_array_equal(f["shots/0/sources/1"].attrs["placed_position"], [0.0, 0.0])
    with h5py.File(merge_sides(sides, tmp_path / "bare.h5"), "r") as f:
        assert "sources" not in f["shots/0"]
