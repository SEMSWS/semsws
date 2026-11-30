# SPDX-License-Identifier: GPL-3.0-or-later
"""Each drawing subcommand runs end to end on the synthetic line."""
import numpy as np
from PIL import Image

from semsws_viz.cli import main


def test_help_lists_every_subcommand(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    for sub in ('cutaway', 'record-section', 'wiggle', 'compose', 'movie', 'modes-compare'):
        assert sub in out


def test_record_section_still_and_frames(line_h5, tmp_path):
    still = tmp_path / 'rs.png'
    assert main(['record-section', str(line_h5), str(still), '--t0', '50', '--size', '300',
                 '--rows', '100', '--end-taper', '100']) == 0
    assert Image.open(still).size == (300, 300)
    times = tmp_path / 'times.txt'
    times.write_text('# step time[s]\n' + ''.join(f'{i} {i * 500.0}\n' for i in range(1, 8)))
    frames = tmp_path / 'frames'
    assert main(['record-section', str(line_h5), str(frames), '--t0', '50', '--size', '200',
                 '--rows', '50', '--end-taper', '100', '--times', str(times), '--interp', '2']) == 0
    assert len(list(frames.iterdir())) == 13


def test_wiggle_still(line_h5, tmp_path):
    out = tmp_path / 'w.png'
    assert main(['wiggle', str(line_h5), str(out), '--t0', '50', '--step', '3', '--tmax', '60',
                 '--at', '30', '--size', '300', '--bins', '200']) == 0
    img = np.asarray(Image.open(out).convert('RGB'))
    assert img.shape == (300, 300, 3)


def test_compose_puts_two_frames_side_by_side(tmp_path):
    left, right, out = tmp_path / 'l', tmp_path / 'r', tmp_path / 'o'
    left.mkdir(), right.mkdir()
    Image.new('RGB', (200, 200), 'black').save(left / 'f0000.png')
    Image.new('RGB', (100, 100), 'gray').save(right / 'f0000.png')
    assert main(['compose', str(left), str(right), str(out), '--epicentre', '0,0',
                 '--view', 'cutaway', '--size', '200']) == 0
    img = Image.open(out / 'f0000.png')
    assert img.size == (400, 200)
    assert np.asarray(img)[:, :200].max() == 255        # the rim ticks are drawn


def test_dispersion_is_small_when_well_sampled(capsys):
    assert main(['dispersion', '--ppw', '12.5']) == 0
    err = float(capsys.readouterr().out.split()[-1])
    assert abs(err) < 1e-4


def test_cutaway_runs_on_its_synthetic_wavefield(tmp_path):
    tex = tmp_path / 'earth.png'
    Image.new('RGB', (64, 32), (40, 90, 160)).save(tex)      # no download in a test
    out = tmp_path / 'frames'
    assert main(['cutaway', str(out), '--synthetic', '--epicentre', '32.54,130.69',
                 '--every', '60', '--size', '120', '--texture', str(tex)]) == 0
    frames = sorted(out.iterdir())
    assert frames and Image.open(frames[0]).size == (120, 120)
