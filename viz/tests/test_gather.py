# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from semsws_viz.gather import bin_rows, envelope, frame_times, line_geometry, load_line


def test_the_line_geometry_is_the_great_circle(line_h5):
    line = load_line(str(line_h5))
    np.testing.assert_allclose(line.along, np.arange(36) * 10.0, atol=1e-9)
    assert line.dist.max() <= 180.0 + 1e-9
    np.testing.assert_allclose(np.abs(line.normal), [0, 0, 1], atol=1e-12)
    # Z is the radial component: the synthetic pulse is all on it
    assert np.abs(line.component('T')).max() < 1e-6
    assert np.abs(line.component('Z')).max() > 0.5


def test_the_envelope_does_not_wrap_the_end_onto_the_start():
    """Regression: the FFT Hilbert transform leaked a record's end onto its start.

    A record that is exactly zero before an arrival and still large at its end
    would get an envelope before the arrival (half the peak on this record).
    Padded and end-tapered, it stays near 1e-5 of it.
    """
    dt, nt = 1.0, 3000
    t = np.arange(nt) * dt
    # a wavetrain that starts smoothly at 1500 s and is still going at the end
    onset = 0.5 * (1 + np.tanh((t - 1500) / 40.0))
    x = onset * np.sin(2 * np.pi * (t - 1500) / 40.0)
    x[t < 1000] = 0.0
    naive = np.abs(__import__('scipy.signal', fromlist=['hilbert']).hilbert(x))
    fixed = envelope(x, dt, end_taper=300.0)
    assert naive[:1000].max() > 1e-3          # the failure this guards against is real
    assert fixed[:1000].max() < 1e-5          # from 0.5 of the peak in this record
    np.testing.assert_allclose(fixed[1700:2500], 1.0, atol=0.05)


def test_bins_keep_the_largest_swing_with_its_sign():
    a = np.array([[0.0, 1.0, -3.0, 2.0, 0.5, -0.1]])
    b, _ = bin_rows(a, 2, signed=True)
    np.testing.assert_array_equal(b, [[-3.0, 2.0]])
    b, _ = bin_rows(a, 2, signed=False)
    np.testing.assert_array_equal(b, [[3.0, 2.0]])


def test_frame_times_follow_the_cutaway_schedule(tmp_path):
    p = tmp_path / 'times.txt'
    p.write_text('# step time[s]\n600 30\n1200 60\n1800 90\n2400 120\n')
    ts = frame_times(str(p), 2, 45.0)
    assert ts == [45.0, 60.0, 75.0, 90.0, 105.0, 120.0]


def test_the_line_runs_the_way_its_names_count():
    # going west: the second station must still be at +3 degrees, not 357
    lon = np.radians([0.0, -3.0, -7.0, -95.0, -200.0])
    pos = np.stack([np.cos(lon), np.sin(lon), np.zeros(5)], axis=1)
    _, _, _, along, _ = line_geometry(pos)
    np.testing.assert_allclose(along, [0, 3, 7, 95, 200], atol=1e-9)


def test_an_open_line_gets_the_same_angles():
    lon = np.radians([0.0, 3.0, 7.0, 20.0])
    pos = np.stack([np.cos(lon), np.sin(lon), np.zeros(4)], axis=1)
    _, _, _, along, dist = line_geometry(pos)
    np.testing.assert_allclose(along, [0, 3, 7, 20], atol=1e-9)
    np.testing.assert_allclose(dist, [0, 3, 7, 20], atol=1e-9)
