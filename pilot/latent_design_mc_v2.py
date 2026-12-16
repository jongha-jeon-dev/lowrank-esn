"""v2 (2026-12-16): identical to latent_design_mc.py except that lag 0 is included.
PILOT (exploratory, not preregistered): does shaping the r x r latent matrix V^T U raise memory capacity at equal rank?
W = Q A Q^T with Q (N x r) orthonormal, so the linear part of the latent recursion is exactly A.
  gauss : current construction (U, V Gaussian)        orth : A random orthogonal        cycle : A cyclic shift
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from lrrc.reservoir import Recurrent, ESN


def make(core, N, r, rng):
    if core in ("dense", "orthogonal"):
        return Recurrent(core, N, 0, rng)
    rec = Recurrent("lowrank", N, r, rng)
    if core != "gauss":
        Q, _ = np.linalg.qr(rng.standard_normal((N, r)))
        if core == "orth":
            A, R = np.linalg.qr(rng.standard_normal((r, r))); A = A * np.sign(np.diag(R))
        else:
            A = np.roll(np.eye(r), 1, axis=0)
        rec.U, rec.V = Q @ A, Q
    return rec


def mc(job, T=9000, wash=500, K=400):
    core, N, r, sr, isc, seed = job
    rng = np.random.default_rng([seed, 7])
    esn = ESN(make(core, N, r, rng), 1, 1.0, sr, isc, rng)
    u = rng.uniform(-1, 1, T); X = esn.run(u[:, None])[wash:]
    n = len(X); ntr = int(0.6 * n); Xtr, Xte = X[:ntr], X[ntr:]
    mx = Xtr.mean(0); Xtr = Xtr - mx; Xte = Xte - mx
    lam, Q = np.linalg.eigh(Xtr.T @ Xtr / ntr); keep = lam > 1e-12 * lam.max()
    Qk = Q[:, keep] / np.sqrt(lam[keep]); Ptr = Xtr @ Qk; Pte = Xte @ Qk
    tot = 0.0
    for k in range(0, K + 1):   # v2: lag 0 included
        y = u[wash - k: T - k]; c = np.corrcoef(Pte @ (Ptr.T @ y[:ntr] / ntr), y[ntr:])[0, 1]
        tot += max(c, 0.0) ** 2 if np.isfinite(c) else 0.0
    return job, tot


if __name__ == "__main__":
    N = 500
    jobs = [(c, N, r, sr, isc, s) for isc in (0.1, 0.5) for sr in (0.9,) for r in (5, 10, 20, 50, 100)
            for c in ("gauss", "orth", "cycle") for s in range(3)]
    jobs += [(c, N, 0, 0.9, isc, s) for isc in (0.1, 0.5) for c in ("dense", "orthogonal") for s in range(3)]
    out = {}
    with Pool(12) as p:
        for job, v in p.imap_unordered(mc, jobs):
            out.setdefault((job[4], job[0], job[2]), []).append(v)
    for k in sorted(out):
        print(f"isc={k[0]} {k[1]:10s} r={k[2]:3d}  MC={np.mean(out[k]):6.2f} +- {np.std(out[k]):.2f}")
    json.dump({str(k): v for k, v in out.items()}, open(os.path.join(HERE, "latent_design_mc_v2.json"), "w"))
