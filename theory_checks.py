"""Numerical checks of the structural results (T1-T3 of the preregistration)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lrrc.reservoir import Recurrent, ESN

OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
res = {}

# ---- T1: closed r-dimensional recursion for z = V^T x --------------------------------
errs = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    for r, leak in ((2, 1.0), (5, 0.6), (20, 0.3)):
        rec = Recurrent("lowrank", 300, r, rng); esn = ESN(rec, 1, leak, 1.1, 0.5, rng)
        u = rng.uniform(-1, 1, (1000, 1)); X = esn.run(u)
        z = np.zeros(r); m = 0.0
        for t in range(1000):
            pre = esn.sr * rec.U @ z + esn.Win[:, 0] + esn.Win[:, 1:] @ u[t]
            z = (1 - leak) * z + leak * rec.V.T @ np.tanh(pre)
            m = max(m, np.abs(X[t] @ rec.V - z).max() / (1e-300 + np.abs(z).max()))
        errs.append(m)
res["T1_max_rel_err"] = float(max(errs)); print("T1 max relative error:", res["T1_max_rel_err"])


# ---- T2: Lyapunov spectrum of the driven reservoir -----------------------------------
def lyap_spectrum(arch, param, N, leak, sr, seed, T=4000, wash=500):
    rng = np.random.default_rng(seed)
    rec = Recurrent(arch, N, param, rng); esn = ESN(rec, 1, leak, sr, 0.5, rng)
    W = sr * rec.dense(); x = np.zeros(N); Q = np.eye(N); s = np.zeros(N)
    u = rng.uniform(-1, 1, (T + wash, 1))
    for t in range(T + wash):
        pre = W @ x + esn.Win[:, 0] + esn.Win[:, 1:] @ u[t]
        J = (1 - leak) * np.eye(N) + leak * (1 - np.tanh(pre) ** 2)[:, None] * W
        x = (1 - leak) * x + leak * np.tanh(pre)
        Q, R = np.linalg.qr(J @ Q)
        if t >= wash:
            s += np.log(np.abs(np.diag(R)) + 1e-300)
    return np.sort(s / T)[::-1]

res["T2"] = []
for leak in (0.3, 0.6):
    for r in (3, 8):
        lam = lyap_spectrum("lowrank", r, 60, leak, 1.2, 0)
        tail = lam[r:]
        row = dict(N=60, r=r, leak=leak, log1mleak=float(np.log(1 - leak)), top=[float(v) for v in lam[:r]],
                   tail_min=float(tail.min()), tail_max=float(tail.max()))
        res["T2"].append(row); print("T2", row)
    lam = lyap_spectrum("dense", 0, 60, leak, 1.2, 0)
    row = dict(N=60, arch="dense", leak=leak, log1mleak=float(np.log(1 - leak)),
               n_near_log1mleak=int((np.abs(lam - np.log(1 - leak)) < 1e-3).sum()),
               min=float(lam.min()), max=float(lam.max()))
    res["T2"].append(row); print("T2", row)


# ---- T3: linear memory capacity vs rank ----------------------------------------------
def memory_capacity(arch, param, N, act, leak, sr, isc, seed, T=9000, wash=500, K=400):
    rng = np.random.default_rng(seed)
    rec = Recurrent(arch, N, param, rng); esn = ESN(rec, 1, leak, sr, isc, rng, activation=act)
    esn.Win[:, 0] = 0.0 if act == "linear" else esn.Win[:, 0]
    u = rng.uniform(-1, 1, T); X = esn.run(u[:, None])[wash:]
    n = len(X); ntr = int(0.6 * n); Xtr, Xte = X[:ntr], X[ntr:]
    mx = Xtr.mean(0); Xtr = Xtr - mx; Xte = Xte - mx
    lam, Q = np.linalg.eigh(Xtr.T @ Xtr / ntr)
    keep = lam > 1e-12 * lam.max()                       # pseudo-inverse readout
    Qk = Q[:, keep] / np.sqrt(lam[keep]); Ptr = Xtr @ Qk; Pte = Xte @ Qk
    tot = 0.0
    for k in range(1, K + 1):
        y = u[wash - k: T - k]; ytr, yte = y[:ntr], y[ntr:]
        pred = Pte @ (Ptr.T @ ytr / ntr)
        c = np.corrcoef(pred, yte)[0, 1]
        tot += max(c, 0.0) ** 2 if np.isfinite(c) else 0.0
    return tot, int(keep.sum())

res["T3"] = []
N = 500
for act, isc in (("linear", 0.5), ("tanh", 0.1), ("tanh", 0.5), ("tanh", 1.0)):
    variants = [("lowrank", r) for r in (2, 5, 10, 20, 50, 100, 200)] + [("sparse", 0.05), ("dense", 0), ("orthogonal", 0)]
    for arch, p in variants:
        v = [memory_capacity(arch, p, N, act, 1.0, 0.9, isc, s) for s in range(3)]
        row = dict(act=act, input_scale=isc, arch=arch, param=p, mc_mean=float(np.mean([a for a, _ in v])),
                   mc_sd=float(np.std([a for a, _ in v])), state_rank=float(np.mean([b for _, b in v])))
        res["T3"].append(row); print("T3", row, flush=True)

json.dump(res, open(os.path.join(OUT, "theory_checks.json"), "w"), indent=1)
