#!/usr/bin/env python3
"""Independent validation of the trusted reference (cpu_ref) against Chakazul's own algorithm.

Re-implements LeniaNDKC.py's Board.rle2cells, Automaton.kernel_shell / calc_kernel / calc_once
(FFT circular convolution, float64, numpy) and replays the initial states dumped by cpu_ref,
comparing every later dump. Expected agreement: ~3e-8 (float32 storage of the .bin dumps).

usage:
  lenia run experiments/crosscheck_chakazul.json --out results/scratch/crosscheck
  python scripts/crosscheck_chakazul.py results/scratch/crosscheck [--preset presets/aquarium.json]
Requires numpy. Exit code 1 if any step <= 10 differs by more than 1e-6.
"""
import argparse
import glob
import json
import os
import sys
from fractions import Fraction

import numpy as np


# ---- LeniaNDKC.py (2D) --------------------------------------------------------------------
def ch2val(c):
    if c in ".b":
        return 0
    if c == "o":
        return 255
    if len(c) == 1:
        return ord(c) - ord("A") + 1
    return (ord(c[0]) - ord("p")) * 24 + (ord(c[1]) - ord("A") + 25)


def rle2cells(st):
    delims = ["", "$", "%", "#", "@A", "@B", "@C", "@D", "@E", "@F"]
    stacks = [[], []]
    last, count = "", ""
    st = st.rstrip("!") + "$"
    for ch in st:
        if ch.isdigit():
            count += ch
        elif ch in "pqrstuvwxy@":
            last = ch
        else:
            if last + ch not in delims:
                v = ch2val(last + ch) / 255
                stacks[0].extend([v] * (int(count) if count else 1))
            else:
                stacks[1].append(stacks[0])
                stacks[1].extend([[]] * ((int(count) if count else 1) - 1))
                stacks[0] = []
            last, count = "", ""
    w = max(len(r) for r in stacks[1])
    return np.asarray([r + [0] * (w - len(r)) for r in stacks[1]], dtype=np.float64)


def kernel_shell(D, p):
    r = p["r"]
    bs = [Fraction(s) for s in p["b"].split(",")]
    B = len(bs)
    Br = B * D / r
    b = np.asarray([float(f) for f in bs])[np.minimum(np.floor(Br).astype(int), B - 1)]
    core = (4 * np.minimum(Br % 1, 1) * (1 - np.minimum(Br % 1, 1))) ** 4
    return (D < r) * core * b


def growth(n, m, s):
    return np.maximum(0, 1 - (n - m) ** 2 / (9 * s ** 2)) ** 4 * 2 - 1


def kernels_fft(params, R, ny, nx):
    mid = [nx // 2, ny // 2]
    I = list(reversed(np.mgrid[0:ny, 0:nx]))
    X = [(i - m) / R for i, m in zip(I, mid)]
    D = np.sqrt(sum(x ** 2 for x in X))
    out = []
    for p in params:
        k = kernel_shell(D, p)
        out.append(np.fft.fft2(k / k.sum()))
    return out


def calc_once(A, KF, params, dt):
    WF = [np.fft.fft2(a) for a in A]
    Dd = [np.zeros_like(a) for a in A]
    Dn = [0.0] * 3
    for k, p in enumerate(params):
        c0, c1 = p["c"]
        pot = np.fft.fftshift(np.real(np.fft.ifft2(KF[k] * WF[c0])))
        Dd[c1] += dt * p["h"] * growth(pot, p["m"], p["s"])
        Dn[c1] += p["h"]
    return [np.clip(A[c] + Dd[c] / Dn[c] if Dn[c] > 0 else A[c], 0, 1) for c in range(3)]


# ---- harness I/O ------------------------------------------------------------------------
def load_bin(path):
    nx, ny, nc = np.fromfile(path, dtype=np.int32, count=3, offset=8)
    a = np.fromfile(path, dtype=np.float32, offset=32).reshape(ny, nx, nc).astype(np.float64)
    return [a[:, :, c] for c in range(nc)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--preset", default="presets/aquarium.json")
    a = ap.parse_args()
    preset = json.load(open(a.preset))
    params = preset["params"]
    R, dt = params[0]["R"], 1.0 / params[0]["T"]

    # RLE decode check vs our decoder is implicit: centered dumps are compared cell by cell.
    worst = 0.0
    files = sorted(glob.glob(os.path.join(a.result_dir, "*_step00000.bin")))
    if not files:
        sys.exit(f"no *_step00000.bin dumps in {a.result_dir}")
    exp = json.load(open(os.path.join(a.result_dir, "experiment.json")))
    for f0 in files:
        prefix = f0[: -len("_step00000.bin")]
        base = os.path.basename(prefix)
        A0 = load_bin(f0)
        ny, nx = A0[0].shape
        task = exp["tasks"][int(base.split("_")[0][4:])]
        scen = task.get("scenario", exp.get("defaults", {}).get("scenario"))
        print(f"== {base} ({nx}x{ny}, scenario {scen})")
        if isinstance(scen, str) and scen.startswith("centered:"):
            name = scen.split(":")[1]
            diff = 0.0
            for c in range(3):
                C = rle2cells(preset["creatures"][name]["cells"][c])
                h, w = C.shape
                E = np.zeros((ny, nx))
                E[(ny - h) // 2:(ny - h) // 2 + h, (nx - w) // 2:(nx - w) // 2 + w] = C
                diff = max(diff, np.abs(A0[c] - E.astype(np.float32)).max())
            print(f"   step    0: initial state vs Chakazul rle2cells + Board.add centering: max diff {diff:.3e}")
            worst = max(worst, diff)
        steps = sorted(int(p[-9:-4]) for p in glob.glob(prefix + "_step*.bin"))
        KF = kernels_fft(params, R, ny, nx)
        A, cur = [x.copy() for x in A0], 0
        for s in steps[1:]:
            for _ in range(s - cur):
                A = calc_once(A, KF, params, dt)
            cur = s
            ours = load_bin(prefix + f"_step{s:05d}.bin")
            err = max(np.abs(ours[c] - A[c]).max() for c in range(3))
            print(f"   step {s:4d}: max |cpu_ref - chakazul_fft| = {err:.3e}")
            if s <= 10:
                worst = max(worst, err)
    ok = worst <= 1e-6
    print(f"worst difference at steps <= 10: {worst:.3e} -> {'PASS' if ok else 'FAIL'} (bound 1e-6)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
