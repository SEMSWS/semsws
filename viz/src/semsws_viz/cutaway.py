# SPDX-License-Identifier: GPL-3.0-or-later
"""Cutaway globe: surface wavefield on the Earth, plus the great-circle disc
through the epicentre showing the wavefield inside (mantle, outer core, inner core).

Usage
  semsws-viz cutaway OUTDIR --synthetic --epicentre LAT,LON   # demo wavefield
  semsws-viz cutaway OUTDIR --sem RUN_VIS_DIR --epicentre LAT,LON --t0 DELAY
      RUN_VIS_DIR holds solid/wavefield/{surface,great_circle}/ and
      fluid/wavefield/great_circle/ written by the `surface` and
      `great_circle` wavefield formats.

Then:  semsws-viz movie OUTDIR out.mp4
"""
import argparse, os, glob
import numpy as np
np.seterr(divide="ignore", invalid="ignore")   # the disc plane is unused under --whole
from PIL import Image, ImageDraw, ImageFont


def main(argv=None):
    ap = argparse.ArgumentParser(prog='semsws-viz cutaway')
    ap.add_argument('out')
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--sem', default=None)
    ap.add_argument('--field', default='VEL')
    ap.add_argument('--texture', default=None,
                    help='equirectangular Earth image; by default the 2k day map '
                         'shipped with pyvista, downloaded once to ~/.cache')
    ap.add_argument('--size', type=int, default=1000)
    ap.add_argument('--every', type=int, default=1, help='use every n-th snapshot')
    ap.add_argument('--title', default='')
    ap.add_argument('--subtitle', default='')
    ap.add_argument('--epicentre', required=True, help='lat,lon of the disc centre (the source)')
    ap.add_argument('--azimuth', type=float, default=90.0)
    ap.add_argument('--t0', type=float, default=0.0, help='run time of the origin (the wavelet delay); the clock shows t - t0')
    ap.add_argument('--gain', type=float, default=1.0, help='colour gain; >1 saturates sooner')
    ap.add_argument('--agc', type=float, default=0.0,
                    help='automatic gain, in snapshots: each frame is scaled by the '
                         'largest value within this many snapshots of it, so late, '
                         'weak arrivals stay visible. 0 keeps one scale for the run')
    ap.add_argument('--style', default='polar', choices=['polar', 'vivid', 'glow'],
                    help='polar: red/blue over the base colours; vivid: bright '
                         'red/cyan with the base dimmed under the wave; glow: '
                         'unsigned amplitude lit white-hot on a darkened base')
    ap.add_argument('--ps', default='off', choices=['off', 'half', 'pair', 'P', 'S'],
                    help='split the disc into P (DIV) and S (CURL normal, the SV '
                         'part in the plane): half = one disc, P on one half and S '
                         'on the other; pair = two globes side by side; P or S = '
                         'the whole disc for one of them. Needs a '
                         'run written with fields [VEL, DIV, CURL]; the surface '
                         'keeps --field.')
    ap.add_argument('--core-boost', type=float, default=3.0,
                    help='with --ps: the cores are drawn at the mantle\'s gain '
                         'times this')
    ap.add_argument('--fixed-gain', action='store_true',
                    help='one colour scale for the whole disc and the whole run: the '
                         '99.5th percentile of |field| over every snapshot and every '
                         'layer. No --agc, no --regions, no --core-boost; how much '
                         'weaker the cores and the late arrivals are is what you see')
    ap.add_argument('--regions', action='store_true',
                    help='own colour scale for the mantle, the outer core and the '
                         'inner core, so the weak core phases show beside the mantle')
    ap.add_argument('--colors', default=None,
                    help='positive and negative wave colours for vivid, as '
                         '"r,g,b;r,g,b" in 0..1 (default bright red and cyan)')
    ap.add_argument('--base', default='layers', choices=['layers', 'slate'],
                    help='disc colour under the waves: textbook layer colours, or '
                         'one dark neutral slate with the boundaries drawn')
    ap.add_argument('--whole', action='store_true',
                    help='no cut: the whole globe with the surface wavefield only, '
                         'north up; --cam is then in (east, epicentre, north)')
    ap.add_argument('--interp', type=int, default=1,
                    help='frames per snapshot interval: n-1 frames are blended '
                         'linearly between each pair of snapshots, so the movie '
                         'runs n times slower without stepping')
    ap.add_argument('--credit', default='semsws')
    ap.add_argument('--cam', default='0.55,0.25,-0.55', help='camera direction in (disc normal, epicentre, along-arc)')
    args = ap.parse_args(argv)
    if args.fixed_gain and (args.agc > 0 or args.regions):
        ap.error('--fixed-gain is one scale for everything: drop --agc and --regions')
    CAM = [float(c) for c in args.cam.split(',')]

    # ---------------------------------------------------------------- geometry
    ELAT, ELON = [float(c) for c in args.epicentre.split(',')]
    AZ = args.azimuth                              # direction the disc leaves the epicentre
    R_CMB, R_ICB = 3480.0 / 6371.0, 1221.5 / 6371.0
    d2r = np.pi / 180


    def unit(v):
        return v / np.linalg.norm(v)


    lat0, lon0 = ELAT * d2r, ELON * d2r
    e0 = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    north = np.array([-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)])
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    t0 = unit(np.cos(AZ * d2r) * north + np.sin(AZ * d2r) * east)
    nrm = unit(np.cross(e0, t0))                   # disc normal

    # camera: in front of the disc, tilted so the kept hemisphere shows too
    if args.whole:
        cam = unit(CAM[0] * east + CAM[1] * e0 + CAM[2] * north)
        zax = np.array([0.0, 0.0, 1.0])
        up = unit(zax - (zax @ cam) * cam)         # geographic north toward the top
    else:
        cam = unit(CAM[0] * nrm + CAM[1] * e0 + CAM[2] * t0)
        up = unit(e0 - (e0 @ cam) * cam)           # epicentre toward the top
    rgt = np.cross(up, cam)

    N = args.size
    R = 0.45 * N
    yy, xx = np.mgrid[0:N, 0:N]
    X = (xx - N * 0.5) / R
    Y = -(yy - N * 0.55) / R
    r2 = X ** 2 + Y ** 2
    on = r2 <= 1.0
    Z = np.sqrt(np.clip(1 - r2, 0, 1))
    # front hit on the sphere, world coordinates
    P = X[..., None] * rgt + Y[..., None] * up + Z[..., None] * cam
    removed = (P @ nrm) > 0                        # the half facing the camera is cut away
    if args.whole:
        removed[...] = False
    # ray (orthographic, direction -cam) against the disc plane p.nrm = 0
    o = X[..., None] * rgt + Y[..., None] * up     # ray origin on the image plane through 0
    denom = -(cam @ nrm)
    s = -(o @ nrm) / denom
    Q = o - s[..., None] * cam
    qr = np.linalg.norm(Q, axis=-1)
    disc = on & removed & (qr <= 1.0)
    surf = on & ~removed
    q_ang = (np.degrees(np.arctan2(Q @ t0, Q @ e0)) + 360) % 360
    lat = np.arcsin(np.clip(P[..., 2], -1, 1))
    lon = np.arctan2(P[..., 1], P[..., 0])

    # ---------------------------------------------------------------- texture
    TEXTURE_URL = 'https://raw.githubusercontent.com/pyvista/pyvista/main/pyvista/examples/2k_earth_daymap.jpg'
    if args.texture is None:
        args.texture = os.path.expanduser('~/.cache/semsws/2k_earth_daymap.jpg')
        if not os.path.exists(args.texture):
            import urllib.request
            os.makedirs(os.path.dirname(args.texture), exist_ok=True)
            urllib.request.urlretrieve(TEXTURE_URL, args.texture)
    tex = np.asarray(Image.open(args.texture).convert('RGB'), np.float32) / 255
    TH, TW = tex.shape[:2]
    u = ((lon + np.pi) / (2 * np.pi) * TW).astype(int) % TW
    v = np.clip(((np.pi / 2 - lat) / np.pi * TH).astype(int), 0, TH - 1)
    base_s = tex[v, u]
    ocean = np.clip((base_s[..., 2] - np.maximum(base_s[..., 0], base_s[..., 1])) * 6, 0, 1)

    # interior colours (textbook layers, muted)
    base_d = np.empty((N, N, 3), np.float32)
    base_d[...] = (0.55, 0.30, 0.18)                               # mantle
    base_d[qr < 1 - 670 / 6371] = (0.48, 0.24, 0.15)                 # lower mantle
    base_d[qr < R_CMB] = (0.80, 0.52, 0.16)                          # outer core
    base_d[qr < R_ICB] = (0.93, 0.80, 0.38)                          # inner core
    if args.base == 'slate':
        base_d[...] = (0.16, 0.17, 0.20)
        base_d[qr < R_CMB] = (0.12, 0.13, 0.16)
        base_d[qr < R_ICB] = (0.20, 0.20, 0.22)
    elif args.style != 'polar':
        # darker cores, so a bright wave colour stands out against them
        base_d[qr < R_CMB] = (0.42, 0.27, 0.10)
        base_d[qr < R_ICB] = (0.50, 0.42, 0.20)
    shade_d = (0.80 - 0.35 * qr ** 2)[..., None]
    lines = np.zeros((N, N), np.float32)
    for rb in (R_CMB, R_ICB, 1 - 670 / 6371):
        lines = np.maximum(lines, np.exp(-((qr - rb) * R / 1.2) ** 2))

    L = unit(np.array([-0.45, 0.55, 0.70]))
    H = unit(L + np.array([0, 0, 1.0]))
    lam = np.clip(X * L[0] + Y * L[1] + Z * L[2], 0, 1)


    # ---------------------------------------------------------------- data
    class SemData:
        def __init__(self, vis):
            self.sdir = os.path.join(vis, 'solid', 'wavefield', 'surface')
            self.gdirs = [os.path.join(vis, side, 'wavefield', 'great_circle') for side in ('solid', 'fluid')]
            info = dict(l.strip().split('=', 1) for l in open(os.path.join(self.sdir, 'info.txt')) if '=' in l)
            self.nlat, self.nlon, self.h = int(info['nlat']), int(info['nlon']), float(info['spacing'])
            ginfo = dict(l.strip().split('=', 1) for l in open(os.path.join(self.gdirs[0], 'info.txt')) if '=' in l)
            self.na, self.nr = int(ginfo['n_angle']), int(ginfo['n_radius'])
            rows = [l.split() for l in open(os.path.join(self.sdir, 'times.txt')) if not l.startswith('#')]
            self.steps = [int(r[0]) for r in rows][::args.every]
            self.times = [float(r[1]) for r in rows][::args.every]

        def surface(self, k):
            f = np.fromfile(os.path.join(self.sdir, f'{args.field}_up_{self.steps[k]:06d}.f32'), np.float32)
            return f.reshape(self.nlat, self.nlon)

        # What the disc shows, per side: the vector field's radial component, or
        # the P part (DIV, both sides) or the S part (CURL normal, the solid
        # only -- a fluid carries no S).
        NAMES = {'field': (None, None), 'P': ('DIV', 'DIV'), 'S': ('CURL_normal', None)}

        def raw_section(self, k, side, kind='field'):
            solid_name, fluid_name = self.NAMES[kind]
            if kind == 'field':
                solid_name, fluid_name = f'{args.field}_radial', args.field
            name = solid_name if side == 'solid' else fluid_name
            if name is None:
                return None
            fn = os.path.join(self.gdirs[0 if side == 'solid' else 1],
                              f'{name}_{self.steps[k]:06d}.f32')
            return np.fromfile(fn, np.float32) if os.path.exists(fn) else None

        def section(self, k, kind='field'):
            out = np.full(self.na * self.nr, np.nan, np.float32)
            for side in ('solid', 'fluid'):
                a = self.raw_section(k, side, kind)
                if a is None:
                    continue
                if side == 'fluid':
                    a = a * self.fluid_gain[kind]
                out = np.where(np.isfinite(out), out, a)
            return out.reshape(self.nr, self.na)

        def match_fluid(self, frames):
            self.fluid_gain = {kind: self._match_fluid(frames, kind)
                               for kind in (('field', 'P') if args.ps != 'off' else ('field',))}
            self.fluid_gain.setdefault('S', 0.0)

        def _match_fluid(self, frames, kind):
            """One gain for the whole run that puts the fluid's scalar on the
            solid's colour scale, taken where the two meet: the largest value in a
            thin shell either side of the core-mantle boundary, over `frames`.
            A per-frame gain would blow the fluid's pre-arrival tail up to full
            colour before any wave has reached the core."""
            r = np.fromfile(os.path.join(self.gdirs[1], 'coords.f32'),
                            np.float32).reshape(-1, 2)[:, 1] / 6371000.0
            above = (r > R_CMB) & (r < R_CMB + 0.04)
            below = (r < R_CMB) & (r > R_CMB - 0.04)
            ps = pf = 0.0
            for k in frames:
                a, b = self.raw_section(k, 'solid', kind), self.raw_section(k, 'fluid', kind)
                if a is None or b is None:
                    continue
                ps = max(ps, float(np.nanmax(np.abs(np.where(above, a, np.nan)))))
                pf = max(pf, float(np.nanmax(np.abs(np.where(below, b, np.nan)))))
            return ps / pf if pf > 0 else 0.0


    class SynthData:
        """Hand-made wavefronts in the same layout as the SEM output."""
        def __init__(self):
            self.nlat, self.nlon, self.h = 181, 360, 1.0
            self.na, self.nr = 720, 300
            self.times = list(np.arange(0, 150 * 60 + 1, 30.0))[::args.every]
            la = np.radians(np.arange(-90, 90.001, 1.0))[:, None]
            lo = np.radians(np.arange(-180, 180, 1.0))[None, :]
            cosd = np.sin(lat0) * np.sin(la) + np.cos(lat0) * np.cos(la) * np.cos(lo - lon0)
            self.D = np.arccos(np.clip(cosd, -1, 1))
            ang = np.radians(np.arange(self.na) * 360 / self.na)[None, :]
            rr = (np.arange(self.nr) / (self.nr - 1))[:, None] * 0.9999
            # distance from the source (20 km deep) to each disc sample, in km
            sx, sy = (1 - 20 / 6371), 0.0
            self.dist = 6371 * np.hypot(rr * np.cos(ang) - sx, rr * np.sin(ang) - sy)
            self.rr = rr + 0 * ang

        @staticmethod
        def wav(tau, T):
            s = tau / T
            return (1 - 2 * (np.pi * s) ** 2) * np.exp(-(np.pi * s) ** 2)

        def surface(self, k):
            t = self.times[k]
            f = np.zeros_like(self.D)
            for arc, sg in ((self.D, 1), (2 * np.pi - self.D, -1)):
                f += sg * self.wav(t - arc * 6371 / 3.9, 55) * np.exp(-arc * 6371 / 40000)
            f += 0.25 * self.wav(t - self.D * 6371 / 11, 30)
            return f / np.sqrt(np.clip(np.sin(self.D), 0.03, 1))

        def section(self, k, kind='field'):
            # one demo field whatever is asked: --ps needs a run's DIV and CURL
            t = self.times[k]
            g = 0.8 * self.wav(t - self.dist / 11.0, 30) - 1.0 * self.wav(t - self.dist / 6.2, 40)
            g = g / np.sqrt(np.maximum(self.dist, 300) / 300)
            core = self.rr < R_CMB
            g = np.where(core, 0.5 * self.wav(t - 1800 - self.dist / 9.0, 35), g)
            return g


    data = SynthData() if args.synthetic else SemData(args.sem)
    if not args.synthetic:
        data.match_fluid(range(len(data.times)))


    def sample_surface(f):
        fi = (np.degrees(lat) + 90) / data.h
        fj = ((np.degrees(lon) + 180) / data.h) % data.nlon
        i0 = np.clip(np.floor(fi).astype(int), 0, data.nlat - 2); a = np.clip(fi - i0, 0, 1)
        j0 = np.floor(fj).astype(int) % data.nlon; b = fj - np.floor(fj); j1 = (j0 + 1) % data.nlon
        return ((1 - a) * (1 - b) * f[i0, j0] + (1 - a) * b * f[i0, j1]
                + a * (1 - b) * f[i0 + 1, j0] + a * b * f[i0 + 1, j1])


    def sample_section(g):
        fa = q_ang / (360 / data.na)
        fr = np.clip(qr, 0, 0.9999) * (data.nr - 1)
        a0 = np.floor(fa).astype(int) % data.na; a1 = (a0 + 1) % data.na; wa = fa - np.floor(fa)
        r0 = np.clip(np.floor(fr).astype(int), 0, data.nr - 2); wr = fr - r0
        g = np.nan_to_num(g)
        return ((1 - wr) * (1 - wa) * g[r0, a0] + (1 - wr) * wa * g[r0, a1]
                + wr * (1 - wa) * g[r0 + 1, a0] + wr * wa * g[r0 + 1, a1])


    # colour scales: one per run, or per frame with --agc; on the disc, one per
    # region with --regions
    nk = len(data.times)
    rfrac = np.arange(data.nr) / (data.nr - 1)
    if args.regions:
        region = np.where(rfrac > R_CMB, 0, np.where(rfrac > R_ICB, 1, 2))
    else:
        region = np.zeros(data.nr, int)
    nreg = region.max() + 1


    KINDS = (('P', 'S') if args.ps in ('half', 'pair')
             else (args.ps,) if args.ps in ('P', 'S') else ('field',))
    if args.ps != 'off' and args.synthetic:
        raise SystemExit('--ps needs --sem output with DIV and CURL')


    def peaks(k, kind):
        g = np.abs(np.nan_to_num(data.section(k, kind)))
        if args.ps != 'off':
            # The P/S discs take a high percentile, not the maximum: the maximum
            # is the few samples next to the source, and scaling to it left the
            # rest of the mantle too faint to read.
            return [np.percentile(g[region == j], 99.5) for j in range(nreg)]
        return [g[region == j].max() for j in range(nreg)]


    frames = range(nk) if args.agc > 0 else range(0, nk, max(1, nk // 20))
    ps = np.array([np.nanmax(np.abs(data.surface(k))) for k in frames])
    pg = {kind: np.array([peaks(k, kind) for k in frames]) for kind in KINDS}  # [frame, region]
    if args.agc > 0:
        w = max(1, int(round(args.agc / args.every)))
        env = lambda p: np.array([p[max(0, k - w):k + w + 1].max(0) for k in range(nk)])
        ps, pg = env(ps), {kind: env(p) for kind, p in pg.items()}
    else:
        ps, pg = np.full(nk, ps.max()), {kind: np.tile(p.max(0), (nk, 1)) for kind, p in pg.items()}
    if args.ps != 'off':
        # The P/S discs. Every layer is drawn at the mantle's gain -- the mantle's
        # largest value over the run, under an envelope taken from the mantle
        # alone -- and the cores at --core-boost times that. A layer normalised to
        # its own maximum is lit at full colour whatever its level: the inner
        # core's DIV and CURL stay a thousand times below the mantle's for the
        # whole run, and on its own scale that looked like a wavefield as strong
        # as the mantle's. The fluid's DIV is matched to the mantle's at the CMB
        # (match_fluid), so the same gain reads across that boundary too.
        raw = {kind: np.array([peaks(k, kind) for k in range(nk)]) for kind in KINDS}
        for kind, p in raw.items():
            top = np.full(nreg, p[:, 0].max() + 1e-30)  # [region], all the mantle's
            if args.agc > 0:
                w = max(1, int(round(args.agc / args.every)))
                mantle = np.array([p[max(0, k - w):k + w + 1, 0].max() for k in range(nk)])
                shape = mantle / top[0]
            else:
                shape = np.ones(nk)
            boost = np.ones(nreg)
            boost[1:] = args.core_boost
            pg[kind] = shape[:, None] * top[None, :] / boost[None, :]
    if args.fixed_gain:
        # The 99.5th percentile of the disc pooled over the whole run, a sample
        # of points from every snapshot: the maximum would be the few samples
        # next to the source.
        for kind in KINDS:
            pool = []
            for k in range(nk):
                g = np.abs(data.section(k, kind)).ravel()
                g = g[np.isfinite(g)]
                pool.append(g[::7])
            ref = float(np.percentile(np.concatenate(pool), 99.5)) + 1e-30
            pg[kind] = np.full((nk, nreg), ref)
    smax = 0.5 / args.gain * ps + 1e-30
    gmax = {kind: 0.5 / args.gain * p + 1e-30 for kind, p in pg.items()}  # [frame, region]

    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', int(N * 0.03))
        font_s = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', int(N * 0.019))
    except OSError:
        font = font_s = ImageFont.load_default()

    RED, BLUE = np.array([0.92, 0.15, 0.12]), np.array([0.12, 0.30, 1.0])
    HOT, COLD = np.array([1.0, 0.22, 0.08]), np.array([0.0, 0.80, 1.0])
    if args.colors:
        HOT, COLD = (np.array([float(c) for c in part.split(',')])
                     for part in args.colors.split(';'))


    def paint(base, f, gamma, opacity):
        """Wave colour over a base image; f is the field over its colour scale."""
        m = np.clip(np.abs(f), 0, 1)
        if args.style == 'polar':
            a = (m ** gamma * opacity)[..., None]
            return base * (1 - a) + np.where(f[..., None] > 0, RED, BLUE) * a
        if args.style == 'vivid':
            a = (m ** 0.45)[..., None]
            col = np.where(f[..., None] > 0, HOT, COLD)
            return base * (1 - 0.75 * a) + col * a * 1.15
        # glow: orange through yellow to white with amplitude
        a = (m ** 0.5)[..., None]
        ramp = np.stack([np.ones_like(m), np.clip(0.25 + 0.9 * m, 0, 1),
                         np.clip(1.6 * m - 0.6, 0, 1)], -1)
        return base * (0.55 * (1 - 0.6 * a)) + ramp * a * 1.1

    bg = np.array([0.02, 0.03, 0.06])
    os.makedirs(args.out, exist_ok=True)
    frame = 0
    def blend(get, k, w):
        a = get(k)
        return a if w == 0 else (1 - w) * a + w * get(k + 1)


    _cache = {}
    def cached(kind, k):
        key = (kind, k)
        if key not in _cache:
            if len(_cache) > 12:
                _cache.clear()
            _cache[key] = data.surface(k) if kind == 's' else data.section(k, kind)
        return _cache[key]


    steps = [(k, j / args.interp) for k in range(nk) for j in range(args.interp)
             if j == 0 or k + 1 < nk]
    for k, w in steps:
        t = (1 - w) * data.times[k] + (w * data.times[k + 1] if w else 0)
        if t < args.t0:
            continue
        tc = t - args.t0
        sm = (1 - w) * smax[k] + (w * smax[k + 1] if w else 0)
        gm = {kind: (1 - w) * g[k] + (w * g[k + 1] if w else 0) for kind, g in gmax.items()}
        # surface
        fs = sample_surface(blend(lambda i: cached('s', i), k, w)) / sm
        fy, fx = np.gradient(fs)
        Nx, Ny, Nz = X + 0.6 * fx, Y - 0.6 * fy, Z.copy()
        nn = np.sqrt(Nx ** 2 + Ny ** 2 + Nz ** 2) + 1e-9
        Nx, Ny, Nz = Nx / nn, Ny / nn, Nz / nn
        lam_b = np.clip(Nx * L[0] + Ny * L[1] + Nz * L[2], 0, 1)
        spec = np.clip(Nx * H[0] + Ny * H[1] + Nz * H[2], 0, 1)
        a = np.clip(np.abs(fs), 0, 1) ** 0.6 * 0.8
        img_s = paint(base_s, fs, 0.6, 0.8)
        img_s = img_s * (0.10 + 1.0 * lam_b ** 0.9)[..., None]
        img_s += ((0.35 * ocean + 1.2 * a) * spec ** 80 + 0.12 * ocean * spec ** 10)[..., None]
        rim = (1 - Z) ** 3
        img_s = img_s * (1 - 0.5 * rim[..., None]) + rim[..., None] * np.array([0.18, 0.32, 0.65]) * (0.3 + lam_b[..., None])

        # disc, one per kind shown
        def disc_image(kind):
            fd = sample_section(blend(lambda i: cached(kind, i), k, w) / gm[kind][region][:, None])
            img_d = paint(base_d * shade_d, fd, 0.55, 0.9)
            return img_d * (1 - 0.6 * lines[..., None]) + 0.6 * lines[..., None] * np.array([1.0, 0.95, 0.85])

        def globe(img_d):
            img = np.where(disc[..., None], img_d, np.where(surf[..., None], img_s, bg))
            # rim of the cut, so the disc reads as a slab
            edge = disc & (qr > 0.993)
            img[edge] = img[edge] * 0.4 + 0.6
            rr = np.sqrt(r2)
            glow = np.exp(-((rr - 1.0) / 0.025) ** 2) * (rr > 1) * np.clip(0.3 + (X * L[0] + Y * L[1]) * 1.2, 0, 1.5)
            return img + glow[..., None] * np.array([0.25, 0.5, 1.0])

        labels = []                       # (x, y, text) in pixels of the first globe
        if args.ps == 'off':
            img = globe(disc_image('field'))
        elif args.ps == 'half':
            # P on the half of the disc that leaves the epicentre along the
            # azimuth, S on the other; the line between them is the radius through
            # the epicentre and its antipode.
            front = q_ang < 180
            img = globe(np.where(front[..., None], disc_image('P'), disc_image('S')))
            for half, text in ((front, 'P'), (~front, 'S')):
                m = disc & half & (qr > 0.55) & (qr < 0.85)
                if m.any():
                    ys, xs = np.nonzero(m)
                    labels.append((xs.mean(), ys.mean(), text))
        elif args.ps in ('P', 'S'):
            img = globe(disc_image(args.ps))
            labels = [(N * 0.5, N * 0.14, 'P  (div v)' if args.ps == 'P'
                       else 'S  (curl v, in plane)')]
        else:
            img = np.concatenate([globe(disc_image('P')), globe(disc_image('S'))], axis=1)
            labels = [(N * 0.3, N * 0.14, 'P  (div v)'), (N * 1.3, N * 0.14, 'S  (curl v, in plane)')]

        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for lx, ly, text in labels:
            d.text((lx - N * 0.012 * len(text) / 2, ly - N * 0.02), text, font=font, fill='white')
        pe = e0 * 1.0
        ex, ey = N * 0.5 + R * (pe @ rgt), N * 0.55 - R * (pe @ up)
        d.text((ex - N * 0.012, ey - N * 0.03), '★', font=font, fill=(255, 220, 0))
        d.text((N * 0.025, N * 0.02), args.title, font=font, fill='white')
        d.text((N * 0.025, N * 0.06), args.subtitle, font=font_s, fill='white')
        h, m, sec = int(tc // 3600), int(tc % 3600 // 60), int(tc % 60)
        d.text((im.width - N * 0.15, N * 0.022), f'{h}:{m:02d}:{sec:02d}', font=font, fill='white')
        note = ', '.join(x for x, on in (('over time', args.agc > 0),
                                         ('per layer', args.regions and args.ps == 'off'),
                                         (f'cores x{args.core_boost:g}',
                                          args.ps != 'off' and args.regions))
                         if on)
        if args.fixed_gain:
            d.text((im.width - N * 0.45, N * 0.965), 'one amplitude scale for the whole run',
                   font=font_s, fill=(200, 200, 200))
        elif note:
            d.text((im.width - N * 0.45, N * 0.965), 'amplitudes normalised ' + note,
                   font=font_s, fill=(200, 200, 200))
        d.text((N * 0.025, N * 0.965), args.credit + ('  |  DEMO: synthetic wavefield' if args.synthetic else ''),
               font=font_s, fill=(200, 200, 200))
        im.save(os.path.join(args.out, f'f{frame:04d}.png'))
        frame += 1
    print(frame, 'frames ->', args.out)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
