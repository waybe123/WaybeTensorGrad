import json

import numpy as np

from . import Tensor, tensor


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, True)


class Module:
    training = True

    def __call__(self, x):
        return self.forward(tensor(x))

    def named_parameters(self):
        seen = set()

        def visit(obj, key):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, Parameter):
                yield key, obj
            elif isinstance(obj, Module):
                for k, v in vars(obj).items():
                    yield from visit(v, key + "." + k if key else k)
            elif isinstance(obj, (list, tuple, dict)):
                for k, v in obj.items() if isinstance(obj, dict) else enumerate(obj):
                    yield from visit(v, key + "." + str(k))

        yield from visit(self, "")

    def parameters(self):
        return [v for _, v in self.named_parameters()]

    def train(self, mode: bool = True):
        self.training = mode
        for value in vars(self).values():
            for m in (
                value
                if isinstance(value, (list, tuple))
                else value.values()
                if isinstance(value, dict)
                else [value]
            ):
                if isinstance(m, Module):
                    m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        return {k: v.data.copy() for k, v in self.named_parameters()}

    def save(self, path: str, optimizer=None):
        arrays = self.state_dict()
        if optimizer:
            arrays.update(optimizer.state_dict())
        arrays["_config"] = np.array(
            json.dumps({k: list(v.shape) for k, v in self.named_parameters()})
        )
        np.savez(path, **arrays)

    def load(self, path: str, optimizer=None):
        with np.load(path, allow_pickle=False) as state:
            if json.loads(str(state["_config"])) != {
                k: list(v.shape) for k, v in self.named_parameters()
            }:
                raise ValueError("Architecture mismatch")
            for k, v in self.named_parameters():
                v.data[:] = state[k]
            if optimizer:
                optimizer.load(state)


def initialize(n: int, m: int, kind: str = "xavier", seed=None):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.uniform(-1, 1, (n, m))
    scale = {
        "normal": 1,
        "kaiming": np.sqrt(2 / n),
        "xavier": np.sqrt(2 / (n + m)),
        "zero": 0,
    }[kind]
    return rng.normal(size=(n, m)) * scale


class Linear(Module):
    def __init__(self, n: int, m: int, seed=None, init: str = "xavier"):
        self.weight = Parameter(initialize(n, m, init, seed))
        self.bias = Parameter(np.zeros(m))

    def forward(self, x):
        return x @ self.weight + self.bias


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Dropout(Module):
    def __init__(self, p: float = 0.5, seed=None):
        if not 0 <= p < 1:
            raise ValueError("Invalid dropout rate")
        self.p = p
        self.rng = np.random.default_rng(seed)

    def forward(self, x):
        return (
            x * (self.rng.random(x.shape) >= self.p) / (1 - self.p)
            if self.training
            else x
        )


def fit(
    model,
    optimizer,
    x,
    y,
    loss,
    validation,
    epochs: int = 100,
    batch: int = 32,
    clip: float = 5.0,
    decay: float = 1.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        model.train()
        ids = rng.permutation(len(y))
        for j in range(0, len(ids), batch):
            s = ids[j : j + batch]
            optimizer.zero_grad()
            loss(model(x[s]), y[s]).backward()
            for p in model.parameters():
                if p.grad is not None:
                    np.clip(p.grad, -clip, clip, out=p.grad)
            optimizer.step()
        optimizer.lr *= decay
        model.eval()
        history.append(
            [
                float(loss(model(x), y).data),
                float(loss(model(validation[0]), validation[1]).data),
            ]
        )
    return history
