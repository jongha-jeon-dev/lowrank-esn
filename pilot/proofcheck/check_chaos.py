import numpy as np
from check import lyap, ky
rng = np.random.default_rng(3)
for (N, r, a, g) in [(60, 8, 0.3, 4.0), (60, 8, 0.1, 5.0), (40, 10, 0.05, 5.0), (60, 6, 1.0, 4.0), (14, 10, 0.1, 5.0)]:
    Q = np.linalg.qr(rng.standard_normal((N, r)))[0]
    U = Q @ rng.standard_normal((r, r)) * g / np.sqrt(r); V = Q
    c = np.zeros(N); xs = [rng.standard_normal(N)]; T = 8000
    for t in range(T + 300): xs.append((1 - a) * xs[-1] + a * np.tanh(U @ (V.T @ xs[-1]) + c))
    Ds = [1 - np.tanh(U @ (V.T @ xx) + c) ** 2 for xx in xs]
    full = lyap(lambda t: (1 - a) * np.eye(N) + a * (Ds[t][:, None] * U) @ V.T, N, T)
    core = lyap(lambda t: (1 - a) * np.eye(r) + a * V.T @ (Ds[t][:, None] * U), r, T)
    if a < 1:
        union = np.sort(np.r_[core, np.full(N - r, np.log(1 - a))])[::-1]
        dev = np.abs(full - union).max(); kap = -np.log(1 - a); bound = r + core[core > 0].sum() / kap
    else:
        dev = np.abs(full[:r] - core).max(); bound = r
    print(f"N={N} r={r} a={a}: core={np.round(core,3)} dev={dev:.1e} D_KY(full)={ky(full):.3f} D_KY(core)={ky(core):.3f} bound={bound:.3f}")
