"""Verification (2026-12-16) of the revised memory-capacity statements.

V1  exact rational rank of the controllability matrix for small N (Proposition: r+1 a.s.)
V2  sensitivity of the Arnoldi Krylov dimension to the breakdown threshold (N=500)
V3  sensitivity of the plug-in estimate to the pseudo-inverse cutoff, and the spectrum
    of the sample state covariance (is the gap really at numerical precision?)
"""
import os, sys, json
import numpy as np
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lrrc.reservoir import Recurrent, ESN

out = {}

# ---- V1: exact rank with rational entries ------------------------------------------------
rng = np.random.default_rng(0); v1 = []
for N, r, a in ((8, 2, 1), (10, 3, 1), (12, 5, sp.Rational(3, 5)), (15, 7, 1), (9, 8, sp.Rational(1, 2))):
    for trial in range(3):
        R = lambda m, n: sp.Matrix(m, n, lambda i, j: sp.Rational(int(rng.integers(-50, 51)), int(rng.integers(1, 20))))
        U, V, w = R(N, r), R(N, r), R(N, 1)
        A = (1 - a) * sp.eye(N) + a * U * V.T
        cols = [w]
        for _ in range(N - 1):
            cols.append(A * cols[-1])
        K = sp.Matrix.hstack(*cols)
        v1.append(dict(N=N, r=r, a=str(a), rank=int(K.rank()), expected=r + 1))
out["V1"] = v1; print("V1", [(d["N"], d["r"], d["rank"]) for d in v1], flush=True)
assert all(d["rank"] == d["expected"] for d in v1)


def build(arch, param, act, isc, seed, N=500, leak=1.0, sr=0.9):
    rng = np.random.default_rng(seed)
    rec = Recurrent(arch, N, param, rng); esn = ESN(rec, 1, leak, sr, isc, rng, activation=act)
    if act == "linear":
        esn.Win[:, 0] = 0.0
    return rng, rec, esn


# ---- V2: Arnoldi breakdown ratios ---------------------------------------------------------
def arnoldi_ratios(A, w):
    N = len(w); Qb = np.zeros((N, N)); q = w / np.linalg.norm(w); ratios = []
    for j in range(N):
        Qb[:, j] = q; v = A @ q; nAq = np.linalg.norm(v)
        for _ in range(2):
            v -= Qb[:, :j + 1] @ (Qb[:, :j + 1].T @ v)
        nv = np.linalg.norm(v); ratios.append(nv / nAq)
        if nv == 0:
            break
        q = v / nv
    return np.array(ratios)

v2 = []
for arch, p in (("lowrank", 2), ("lowrank", 20), ("lowrank", 50), ("lowrank", 200), ("sparse", 0.05), ("dense", 0), ("orthogonal", 0)):
    _, rec, esn = build(arch, p, "linear", 0.5, 0)
    A = 0.9 * rec.dense(); w = esn.Win[:, 1]
    rat = arnoldi_ratios(A, w)
    row = dict(arch=arch, param=p, dims={str(t): int(np.argmax(rat < t)) + 1 if (rat < t).any() else len(rat) for t in (1e-6, 1e-8, 1e-10, 1e-12)},
               ratio_at_exact=(float(rat[p]) if arch == "lowrank" else None),
               max_ratio_before=(float(rat[:p].min()) if arch == "lowrank" else float(rat.min())))
    v2.append(row); print("V2", row, flush=True)
out["V2"] = v2

# ---- V3: plug-in estimate vs cutoff; covariance spectrum ----------------------------------
def plugin(esn, rng, cutoffs, T=9000, wash=500, K=400):
    u = rng.uniform(-1, 1, T); X = esn.run(u[:, None])[wash:]
    n = len(X); ntr = int(0.6 * n); Xtr, Xte = X[:ntr], X[ntr:]
    mx = Xtr.mean(0); Xtr = Xtr - mx; Xte = Xte - mx
    lam, Q = np.linalg.eigh(Xtr.T @ Xtr / ntr); res = {}
    for c in cutoffs:
        keep = lam > c * lam.max(); Qk = Q[:, keep] / np.sqrt(lam[keep]); Ptr = Xtr @ Qk; Pte = Xte @ Qk
        tot = 0.0
        for k in range(0, K + 1):
            y = u[wash - k: T - k]; cc = np.corrcoef(Pte @ (Ptr.T @ y[:ntr] / ntr), y[ntr:])[0, 1]
            tot += max(cc, 0.0) ** 2 if np.isfinite(cc) else 0.0
        res[str(c)] = (round(tot, 2), int(keep.sum()))
    rel = np.sort(lam)[::-1] / lam.max()
    return res, rel

v3 = []
for arch, p in (("lowrank", 20), ("lowrank", 50), ("lowrank", 200), ("dense", 0), ("orthogonal", 0)):
    rng, rec, esn = build(arch, p, "linear", 0.5, 0)
    res, rel = plugin(esn, rng, (1e-8, 1e-10, 1e-12, 1e-14, 1e-16))
    exact = p + 1 if arch == "lowrank" else 500
    row = dict(arch=arch, param=p, exact=exact, estimate_by_cutoff=res,
               rel_eig_at={str(i): float(rel[i - 1]) for i in (10, 20, 35, 50, 80, 130, 200) if i <= len(rel)},
               n_rel_above_eps=int((rel > 2.2e-16).sum()))
    v3.append(row); print("V3", row, flush=True)
out["V3"] = v3
json.dump(out, open(os.path.join(HERE, "out", "mc_verify.json"), "w"), indent=1)
