"""Revision (2026-12-16) of the memory-capacity check T3 in theory_checks.py.

Changes against T3:
  * lags k = 0..K instead of 1..K, so the sum matches the definition in the paper
    (k = 0 is the most recent input that enters the state);
  * everything else (N, seeds, estimator, numerical cutoff) is unchanged, so the
    numerical gap described by Ballarin, Grigoryeva and Ortega (JMLR 25(243), 2024)
    is reproduced rather than hidden.
The exact linear value is the dimension of the Krylov subspace K(A, W_in), which is
r + 1 almost surely for the low-rank reservoir and N for the full-rank ones.
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lrrc.reservoir import Recurrent, ESN

OUT = os.path.join(HERE, "out")


def memory_capacity(job, T=9000, wash=500, K=400):
    arch, param, N, act, leak, sr, isc, seed = job
    rng = np.random.default_rng(seed)
    rec = Recurrent(arch, N, param, rng); esn = ESN(rec, 1, leak, sr, isc, rng, activation=act)
    esn.Win[:, 0] = 0.0 if act == "linear" else esn.Win[:, 0]
    u = rng.uniform(-1, 1, T); X = esn.run(u[:, None])[wash:]
    n = len(X); ntr = int(0.6 * n); Xtr, Xte = X[:ntr], X[ntr:]
    mx = Xtr.mean(0); Xtr = Xtr - mx; Xte = Xte - mx
    lam, Q = np.linalg.eigh(Xtr.T @ Xtr / ntr)
    keep = lam > 1e-12 * lam.max()                       # pseudo-inverse readout, as in T3
    Qk = Q[:, keep] / np.sqrt(lam[keep]); Ptr = Xtr @ Qk; Pte = Xte @ Qk
    curve = []
    for k in range(0, K + 1):                            # lag 0 included
        y = u[wash - k: T - k]; ytr, yte = y[:ntr], y[ntr:]
        c = np.corrcoef(Pte @ (Ptr.T @ ytr / ntr), yte)[0, 1]
        curve.append(max(c, 0.0) ** 2 if np.isfinite(c) else 0.0)
    # Krylov dimension for the linear case, by SVD of the orthonormalised Krylov basis (Arnoldi)
    kdim = None
    if act == "linear":
        A = (1 - leak) * np.eye(N) + leak * sr * rec.dense(); w = esn.Win[:, 1]
        Qb = np.zeros((N, N)); q = w / np.linalg.norm(w); kdim = 0
        for j in range(N):
            Qb[:, j] = q; kdim = j + 1
            v = A @ q
            for _ in range(2):                           # re-orthogonalise twice
                v -= Qb[:, :j + 1] @ (Qb[:, :j + 1].T @ v)
            nv = np.linalg.norm(v)
            if nv < 1e-10 * np.linalg.norm(A @ q):
                break
            q = v / nv
    return job, float(sum(curve)), float(curve[0]), int(keep.sum()), kdim


if __name__ == "__main__":
    N = 500
    jobs = []
    for act, isc in (("linear", 0.5), ("tanh", 0.1), ("tanh", 0.5), ("tanh", 1.0)):
        variants = [("lowrank", r) for r in (2, 5, 10, 20, 50, 100, 200)] + [("sparse", 0.05), ("dense", 0), ("orthogonal", 0)]
        jobs += [(a, p, N, act, 1.0, 0.9, isc, s) for a, p in variants for s in range(3)]
    acc = {}
    with Pool(12) as pool:
        for job, mc, mc0, srank, kdim in pool.imap_unordered(memory_capacity, jobs):
            acc.setdefault(job[:7], []).append((mc, mc0, srank, kdim))
    rows = []
    for key in sorted(acc, key=str):
        arch, p, N_, act, leak, sr, isc = key; v = acc[key]
        exact = (p + 1 if arch == "lowrank" else N_) if act == "linear" else None
        row = dict(act=act, input_scale=isc, arch=arch, param=p,
                   mc_mean=float(np.mean([a[0] for a in v])), mc_sd=float(np.std([a[0] for a in v])),
                   mc_lag0=float(np.mean([a[1] for a in v])), state_rank=float(np.mean([a[2] for a in v])),
                   krylov_dim_arnoldi=(float(np.mean([a[3] for a in v])) if act == "linear" else None),
                   exact_linear=exact)
        rows.append(row); print(row, flush=True)
    json.dump({"T3v2": rows}, open(os.path.join(OUT, "mc_checks_v2.json"), "w"), indent=1)
