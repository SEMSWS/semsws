# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-velocity error of the spectral-element discretisation, by Bloch analysis.

    semsws-viz dispersion [--order 4] [--ppw 4.45,5.5,6,7,8,10,12.5]

A periodic 1-D mesh of GLL elements of degree --order with a diagonal (GLL)
mass matrix, the scheme semsws uses; the acoustic branch of its Bloch spectrum
against the exact dispersion relation, at points per wavelength as semsws's
resolution check counts them (v * (order + 1) / (f * h)). Negative is slow: the
short wavelengths lag. Near a Bloch band edge (wavelength = 2h/m) the branch
assignment is ambiguous and the number reads poorly; take the trend.
"""
from __future__ import annotations

import argparse

import numpy as np
from numpy.polynomial import legendre as L


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='semsws-viz dispersion', description=__doc__.split('\n\n')[0])
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--ppw', default='4.45,5.5,6,6.5,7,8,12.5')
    return ap


def element(N):
    c = np.zeros(N + 1)
    c[-1] = 1
    x = np.concatenate(([-1], np.sort(np.real(L.legroots(L.legder(c)))), [1]))
    w = 2 / (N * (N + 1) * L.legval(x, c) ** 2)
    n = N + 1
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = (np.prod([x[i] - x[m] for m in range(n) if m not in (i, j)])
                           / np.prod([x[j] - x[m] for m in range(n) if m != j]))
        D[i, i] = sum(1 / (x[i] - x[m]) for m in range(n) if m != i)
    J = 0.5          # unit element
    return (D.T * w) @ D / J, w * J


def phase_error(N, ppw):
    K, M = element(N)
    n = N + 1
    lam = ppw / (N + 1)
    k = 2 * np.pi / lam
    T = np.zeros((n, N), complex)
    T[:N, :N] = np.eye(N)
    T[N, 0] = np.exp(1j * k)
    Kb = T.conj().T @ K @ T
    Mb = np.real(T.conj().T @ np.diag(M) @ T)
    om = np.sort(np.sqrt(np.abs(np.linalg.eigvals(np.linalg.solve(Mb, Kb)))))
    return om[min(int(k / np.pi * (1 - 1e-12)), N - 1)] / k - 1


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    print('PPW (semsws)  wavelength/element  phase-velocity error')
    for p in (float(x) for x in args.ppw.split(',')):
        print(f'{p:12.2f}  {p / (args.order + 1):18.3f}  {phase_error(args.order, p):+.2e}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
