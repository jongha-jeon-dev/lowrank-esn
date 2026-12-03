"""Benchmark time series. Every generator is a deterministic function of (length, seed).

Each returns a dict with
  u : (L, d_in)  input sequence        y : (L, d_out) target sequence
  autonomous : True when the task is one-step-ahead prediction of the series itself
               (u[t] = s[t], y[t] = s[t+1]); free-running prediction is then defined.
  dt : sampling interval in the system's time unit (1 for maps).
Series are NOT standardised here; that is done with training statistics in the runner.
"""
import numpy as np

DISCARD = 2000  # transient steps dropped from every generated trajectory


def _rk4(f, x, h):
    k1 = f(x); k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
    return x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _flow(f, x0, n, dt, sub):
    h = dt / sub
    x = np.array(x0, float)
    for _ in range(DISCARD * sub):
        x = _rk4(f, x, h)
    out = np.empty((n, len(x)))
    for i in range(n):
        out[i] = x
        for _ in range(sub):
            x = _rk4(f, x, h)
    return out


def _auto(s, dt):
    s = np.asarray(s, float)
    if s.ndim == 1:
        s = s[:, None]
    return dict(u=s[:-1], y=s[1:], autonomous=True, dt=dt)


def henon(L, seed, a=1.4, b=0.3):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-0.1, 0.1, 2)
    out = np.empty(L + 1)
    for i in range(DISCARD + L + 1):
        x, y = 1.0 - a * x * x + y, b * x
        if i >= DISCARD:
            out[i - DISCARD] = x
    return _auto(out, 1.0)


def logistic(L, seed, r=3.9):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 0.8)
    out = np.empty(L + 1)
    for i in range(DISCARD + L + 1):
        x = r * x * (1.0 - x)
        if i >= DISCARD:
            out[i - DISCARD] = x
    return _auto(out, 1.0)


def lorenz(L, seed, dt=0.02, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    rng = np.random.default_rng(seed)
    f = lambda v: np.array([sigma * (v[1] - v[0]), v[0] * (rho - v[2]) - v[1], v[0] * v[1] - beta * v[2]])
    return _auto(_flow(f, [1.0, 1.0, 20.0] + rng.uniform(-1, 1, 3), L + 1, dt, 2), dt)


def rossler(L, seed, dt=0.1, a=0.2, b=0.2, c=5.7):
    rng = np.random.default_rng(seed)
    f = lambda v: np.array([-v[1] - v[2], v[0] + a * v[1], b + v[2] * (v[0] - c)])
    return _auto(_flow(f, [1.0, 1.0, 0.0] + rng.uniform(-1, 1, 3), L + 1, dt, 5), dt)


def lorenz96(L, seed, dt=0.05, D=8, F=8.0):
    rng = np.random.default_rng(seed)
    f = lambda v: (np.roll(v, -1) - np.roll(v, 2)) * np.roll(v, 1) - v + F
    return _auto(_flow(f, F + rng.uniform(-1, 1, D), L + 1, dt, 5), dt)


def mackey_glass(L, seed, tau=17.0, beta=0.2, gamma=0.1, n=10, h=0.1):
    """Delay equation x' = beta x(t-tau)/(1+x(t-tau)^n) - gamma x, RK4 with linear
    interpolation of the delayed term at half steps; sampled every 1 time unit."""
    rng = np.random.default_rng(seed)
    d = int(round(tau / h)); per = int(round(1.0 / h))
    total = (DISCARD + L + 1) * per
    x = np.empty(total + d + 1)
    x[: d + 1] = 1.2 + rng.uniform(-0.1, 0.1, d + 1)
    g = lambda xc, xd: beta * xd / (1.0 + xd ** n) - gamma * xc
    for i in range(d, d + total):
        xd0, xd1 = x[i - d], x[i - d + 1]
        xdh = 0.5 * (xd0 + xd1)
        k1 = g(x[i], xd0); k2 = g(x[i] + 0.5 * h * k1, xdh)
        k3 = g(x[i] + 0.5 * h * k2, xdh); k4 = g(x[i] + h * k3, xd1)
        x[i + 1] = x[i] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    s = x[d + DISCARD * per:: per][: L + 1]
    return _auto(s, 1.0)


def narma(L, seed, order=10):
    """NARMA-n driven task (Atiya & Parlos 2000): predict y[t] from the input history.
    The recursion occasionally diverges; such a draw is discarded and the input is redrawn
    from the stream (seed, k), k = 1, 2, ... (k = 0 is the plain seed)."""
    n = DISCARD + L
    a, b, c, d = (0.3, 0.05, 1.5, 0.1) if order <= 10 else (0.2, 0.004, 1.5, 0.001)
    for k in range(50):
        rng = np.random.default_rng(seed if k == 0 else [seed, k])
        u = rng.uniform(0.0, 0.5, n)
        y = np.zeros(n)
        with np.errstate(all="ignore"):
            for t in range(order - 1, n - 1):
                y[t + 1] = a * y[t] + b * y[t] * y[t - order + 1: t + 1].sum() + c * u[t - order + 1] * u[t] + d
                if not abs(y[t + 1]) < 1e3:
                    break
            else:
                return dict(u=u[DISCARD:, None], y=y[DISCARD:, None], autonomous=False, dt=1.0)
    raise FloatingPointError("NARMA diverged 50 times")


def regime_switch_ar1(L, seed, phi=(0.9, -0.7), p_stay=0.98, sigma=1.0):
    """Two-regime Markov-switching AR(1). Stochastic; only one-step prediction is scored."""
    rng = np.random.default_rng(seed)
    n = DISCARD + L + 1
    s = 0; x = 0.0; out = np.empty(n)
    sw = rng.random(n) > p_stay; eps = rng.standard_normal(n) * sigma
    for t in range(n):
        if sw[t]:
            s = 1 - s
        x = phi[s] * x + eps[t]
        out[t] = x
    d = _auto(out[DISCARD:], 1.0)
    d["stochastic"] = True
    return d


def _first(d):
    return dict(d, u=d["u"][:, :1], y=d["y"][:, :1])


SYSTEMS = {
    "henon": henon, "logistic": logistic, "lorenz": lorenz, "rossler": rossler,
    "mackey_glass": mackey_glass, "lorenz96": lorenz96,
    "narma10": lambda L, seed: narma(L, seed, 10),
    "regime_switch_ar1": regime_switch_ar1,
    # partially observed flows: only the first coordinate is seen and predicted
    "lorenz_x": lambda L, seed: _first(lorenz(L, seed)),
    "rossler_x": lambda L, seed: _first(rossler(L, seed)),
}
FREE_RUN = ("henon", "logistic", "lorenz", "rossler", "mackey_glass", "lorenz96", "lorenz_x", "rossler_x")
