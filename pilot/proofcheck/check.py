import numpy as np
rng = np.random.default_rng(0)

def lyap(mats_fn, n, T, burn=200):
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]; s = np.zeros(n)
    for t in range(T + burn):
        Q, R = np.linalg.qr(mats_fn(t) @ Q)
        if t >= burn: s += np.log(np.abs(np.diag(R)) + 1e-300)
    return np.sort(s / T)[::-1]

def ky(l):
    l = np.sort(l)[::-1]; c = np.cumsum(l)
    if l[0] < 0: return 0.0
    j = np.max(np.where(c >= 0)[0])
    if j == len(l) - 1: return float(len(l))
    return (j + 1) + c[j] / abs(l[j + 1])

def main():
    # --- A. closed-loop reduction with bias and offset b (Prop 3), incl. z-tilde closure
    N, r, d, a = 80, 3, 2, 0.4
    U = rng.standard_normal((N, r)) * 1.2 / np.sqrt(N); V = rng.standard_normal((N, r))
    Win = rng.uniform(-1, 1, (N, d + 1)); Wout = rng.standard_normal((N, d)) / np.sqrt(N); b = rng.standard_normal(d)
    x = rng.standard_normal(N)
    Vt = np.hstack([V, Wout]); Ut = np.hstack([U, Win[:, 1:]]); ct = Win[:, 0] + Win[:, 1:] @ b
    zt = Vt.T @ x; err = 0
    for t in range(500):
        y = Wout.T @ x + b
        x = (1 - a) * x + a * np.tanh(U @ (V.T @ x) + Win @ np.r_[1, y])
        zt = (1 - a) * zt + a * Vt.T @ np.tanh(Ut @ zt + ct)
        err = max(err, np.abs(Vt.T @ x - zt).max())
    print("A closed-loop max err", err)

    # --- B. Lyapunov split + KY bound on autonomous low-rank systems (chaotic gains)
    for (N, r, a, g) in [(40, 3, 0.3, 6.0), (40, 4, 0.6, 8.0), (30, 2, 0.5, 10.0), (30, 5, 0.9, 6.0), (12, 6, 0.2, 8.0)]:
        U = rng.standard_normal((N, r)) * g / np.sqrt(N); V = rng.standard_normal((N, r)) / np.sqrt(N)
        c = rng.uniform(-1, 1, N) * 0.3
        xs = [rng.standard_normal(N)]
        T = 6000
        for t in range(T + 300): xs.append((1 - a) * xs[-1] + a * np.tanh(U @ (V.T @ xs[-1]) + c))
        Ds = [1 - np.tanh(U @ (V.T @ xx) + c) ** 2 for xx in xs]
        full = lyap(lambda t: (1 - a) * np.eye(N) + a * (Ds[t][:, None] * U) @ V.T, N, T)
        core = lyap(lambda t: (1 - a) * np.eye(r) + a * V.T @ (Ds[t][:, None] * U), r, T)
        union = np.sort(np.r_[core, np.full(N - r, np.log(1 - a))])[::-1]
        kap = -np.log(1 - a); Sp = core[core > 0].sum()
        print(f"B N={N} r={r} a={a}: core={np.round(core,3)} max|full-union|={np.abs(full-union).max():.2e} "
              f"D_KY={ky(full):.3f} bound={r+Sp/kap:.3f}")

    # --- C. KY bound, random spectra stress test
    bad = 0
    for _ in range(200000):
        r = rng.integers(1, 6); n = rng.integers(r, 12); kap = rng.uniform(0.05, 3)
        mu = rng.normal(0, 1.5, r)
        l = np.r_[mu, np.full(n - r, -kap)]
        if ky(l) > r + mu[mu > 0].sum() / kap + 1e-9: bad += 1
    print("C KY violations", bad)

    # --- D. linear MC subspace: stationary centred states in span(w)+col(U); transient is not
    N, r, a = 60, 4, 0.5
    U = rng.standard_normal((N, r)) * 0.5 / np.sqrt(N); V = rng.standard_normal((N, r)) / np.sqrt(N) * 3
    Win = rng.uniform(-1, 1, (N, 2))
    for x0 in (np.zeros(N), rng.standard_normal(N)):
        x = x0.copy(); X = []
        for t in range(3000):
            x = (1 - a) * x + a * (U @ (V.T @ x) + Win @ np.r_[1, rng.uniform(-1, 1)]); X.append(x)
        X = np.array(X)
        for lo in (0, 200):
            Xc = X[lo:] - X[lo:].mean(0); s = np.linalg.svd(Xc, compute_uv=False)
            print("D x0zero" if not x0.any() else "D x0rand", "discard", lo, "rank", int((s > 1e-9 * s[0]).sum()))


if __name__ == "__main__":
    main()
