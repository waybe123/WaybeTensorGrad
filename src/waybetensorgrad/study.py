from time import perf_counter

import numpy as np

from . import Tensor, cross_entropy, gradcheck, mse
from .nn import Linear, Sequential, Tanh, fit
from .optim import Adam


def performance(seed: int):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, 32))
    w = rng.normal(size=(32, 16))
    weight = Tensor(w.copy(), True)
    opt = Adam([weight])
    a = torch.tensor(x)
    b = torch.tensor(w, requires_grad=True)

    def forward():
        return (Tensor(x) @ weight).tanh().sum()

    def reference():
        return (a @ b).tanh().sum()

    values = {}
    for name, fn in [
        ("numpy", lambda: np.tanh(x @ w).sum()),
        ("engine", forward),
        ("torch", reference),
    ]:
        fn()
        times = []
        for _ in range(101):
            weight.grad = None
            b.grad = None
            start = perf_counter()
            z = fn()
            mid = perf_counter()
            if name != "numpy":
                z.backward()
            end = perf_counter()
            times.append([(mid - start) * 1e6, (end - mid) * 1e6])
        f, g = np.median(times, axis=0)
        values[name] = dict(
            forward_us=float(f), backward_us=None if name == "numpy" else float(g)
        )
    forward().backward()
    values["gradient_vs_torch"] = float(np.max(abs(weight.grad - b.grad.numpy())))
    values["nodes"] = len(forward().topo())
    start = perf_counter()
    for _ in range(100):
        opt.zero_grad()
        forward().backward()
        opt.step()
    sec = perf_counter() - start
    values.update(step_us=sec * 1e4, samples_per_second=6400 / sec)
    return values


def run(seed: int = 42, action: str = "benchmark", epochs: int = 100):
    rng = np.random.default_rng(seed)
    results = {}
    for name in ["xor"] if action == "demo" else ["linear", "xor", "iris"]:
        if name == "linear":
            x = rng.normal(size=(200, 3))
            y = x @ np.array([[2.0], [-1.0], [0.3]]) + 0.4
            m = Linear(3, 1, seed=seed)
            loss = mse
        else:
            if name == "xor":
                x = np.tile(
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], (50, 1)
                ) + rng.normal(scale=0.04, size=(200, 2))
                y = np.tile([0, 1, 1, 0], 50)
            else:
                from sklearn.datasets import load_iris

                x, y = load_iris(return_X_y=True)
            m = Sequential(
                Linear(x.shape[1], 16, seed),
                Tanh(),
                Linear(16, int(y.max() + 1), seed + 1),
            )
            loss = cross_entropy
        ids = rng.permutation(len(x))
        va, tr = np.split(ids, [len(x) // 5])
        x = (x - x[tr].mean(0)) / x[tr].std(0)
        hist = fit(
            m,
            Adam(m.parameters(), lr=0.025),
            x[tr],
            y[tr],
            loss,
            (x[va], y[va]),
            epochs=epochs,
            seed=seed,
        )
        results[name] = dict(history=hist, validation_loss=hist[-1][1])
        if name != "linear":
            for k, j in [("train", tr), ("validation", va)]:
                results[name][k + "_accuracy"] = float(
                    (m(x[j]).data.argmax(1) == y[j]).mean()
                )
    if action == "benchmark":
        import psutil

        results.update(
            timings=performance(seed),
            gradcheck=gradcheck(
                lambda z: cross_entropy(z, [0, 1]), rng.normal(size=(2, 3))
            ),
            peak_ram_mb=getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6,
        )
    return results
