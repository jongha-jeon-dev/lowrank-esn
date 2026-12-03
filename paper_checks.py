"""Extra checks for the manuscript (exploratory, run after all experiments):
T4  direct check of the closed-loop reduction (Prop. 3): free run of the full N-dimensional
    model versus the (r+d)-dimensional recursion for (V^T x, Wout^T x).
T5  wall-clock time per reservoir step (preregistered secondary analysis, section 7).
T6  full driven Lyapunov spectrum for a figure."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lrrc.reservoir import Recurrent, ESN, ridge_path
from lrrc.experiment import get_data, segments

OUT = os.path.join(HERE, "out"); res = {}

# ---- T4 ------------------------------------------------------------------------------
rows = []
for system in ("lorenz_x", "henon", "lorenz"):
    for r, leak in ((3, 1.0), (5, 0.6), (20, 0.3)):
        for seed in range(3):
            d = get_data(system, seed); seg = segments()
            rec = Recurrent("lowrank", 500, r, np.random.default_rng([seed, 1]))
            esn = ESN(rec, d["u"].shape[1], leak, 0.8, 0.5, np.random.default_rng([seed, 2]))
            X = esn.run(d["u"])
            Wb, b0 = ridge_path(X[seg["train"]], d["y"][seg["train"]], (1e-6,))[0]
            x = X[seg["train"].stop - 1].copy()
            U, V = esn.sr * rec.U, rec.V
            Ut = np.hstack([U, esn.Win[:, 1:]]); Vt = np.hstack([V, Wb])      # N x (r+d)
            c = esn.Win[:, 0] + esn.Win[:, 1:] @ b0
            zt = Vt.T @ x; m = 0.0
            for t in range(200):
                x = esn.step(x, Wb.T @ x + b0)
                zt = (1 - leak) * zt + leak * Vt.T @ np.tanh(Ut @ zt + c)
                m = max(m, np.abs(Vt.T @ x - zt).max() / np.abs(zt).max())
                if t == 19: m20 = m
            rows.append(dict(system=system, r=r, leak=leak, seed=seed, max_rel_err_20=float(m20), max_rel_err_200=float(m),
                             closed_rank=int(np.linalg.matrix_rank(Ut @ Vt.T))))
            print("T4", rows[-1], flush=True)
res["T4"] = rows

# ---- T5 ------------------------------------------------------------------------------
rows = []
rng = np.random.default_rng(0)
for N in (500, 2000, 8000):
    variants = [("lowrank", 5), ("lowrank", 20), ("lowrank", 200), ("sparse", 0.01), ("sparse", 0.05), ("dense", 0)]
    for arch, p in variants:
        rec = Recurrent(arch, N, p, rng); esn = ESN(rec, 1, 0.6, 0.8, 0.5, rng)
        x = rng.standard_normal(N) * 0.1; u = np.array([0.3])
        n = 2000 if N <= 2000 else 300
        best = np.inf
        for rep in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                x = esn.step(x, u)
            best = min(best, (time.perf_counter() - t0) / n)
        rows.append(dict(N=N, arch=arch, param=p, usec_per_step=best * 1e6)); print("T5", rows[-1], flush=True)
res["T5"] = rows

# ---- T6 ------------------------------------------------------------------------------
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
res["T6"] = {f"{a}_{p}": [float(v) for v in lyap_spectrum(a, p, 60, 0.3, 1.2, 0)] for a, p in (("lowrank", 3), ("lowrank", 8), ("dense", 0))}
json.dump(res, open(os.path.join(OUT, "paper_checks.json"), "w"), indent=1)
print("done")
