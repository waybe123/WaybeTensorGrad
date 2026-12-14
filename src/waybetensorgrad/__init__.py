"""NumPy reverse-mode differentiation on floating point arrays."""

import numpy as np


def reduce_to(g, shape):
    g = np.asarray(g)
    while g.ndim > len(shape):
        g = g.sum(0)
    return g.sum(
        axis=tuple(i for i, s in enumerate(shape) if s == 1), keepdims=True
    ).reshape(shape)


def tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad: bool = False, edges=(), op: str = "leaf"):
        self.data = np.asarray(data)
        if self.data.dtype.kind != "f":
            self.data = self.data.astype(float)
        self.edges = [(p, f) for p, f in edges if p.requires_grad]
        self.requires_grad = requires_grad or bool(self.edges)
        self.grad = None
        self.op = op

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def topo(self):
        stack = [(self, False)]
        seen = set()
        order = []
        while stack:
            x, done = stack.pop()
            if done:
                order.append(x)
            elif x not in seen:
                seen.add(x)
                stack.append((x, True))
                stack.extend((p, False) for p, _ in x.edges)
        return order

    def backward(self, gradient=None, retain_graph: bool = False):
        if not self.requires_grad:
            raise ValueError("No gradient requested")
        if gradient is None and self.data.size != 1:
            raise ValueError("Provide upstream gradient")
        grad = np.ones_like(self.data) if gradient is None else np.asarray(gradient)
        if grad.shape != self.shape:
            raise ValueError("Gradient shape mismatch")
        pending = {self: grad}
        for x in reversed(self.topo()):
            if x.op == "released":
                raise RuntimeError("Graph released")
            g = pending.pop(x)
            x.grad = g.copy() if x.grad is None else x.grad + g
            for parent, fn in x.edges:
                pending[parent] = pending.get(parent, 0) + reduce_to(
                    fn(g), parent.shape
                )
            if x.edges and not retain_graph:
                x.edges = []
                x.op = "released"

    def unary(self, value, fn, op):
        return Tensor(value, edges=[(self, fn)], op=op)

    def __add__(self, b):
        b = tensor(b)
        return Tensor(
            self.data + b.data, edges=[(self, lambda g: g), (b, lambda g: g)], op="add"
        )

    __radd__ = __add__

    def __neg__(self):
        return self * (-1.0)

    def __sub__(self, b):
        return self + (-tensor(b))

    def __rsub__(self, b):
        return tensor(b) - self

    def __mul__(self, b):
        b = tensor(b)
        return Tensor(
            self.data * b.data,
            edges=[(self, lambda g: g * b.data), (b, lambda g: g * self.data)],
            op="multiply",
        )

    __rmul__ = __mul__

    def __truediv__(self, b):
        return self * tensor(b) ** -1

    def __rtruediv__(self, b):
        return tensor(b) / self

    def __pow__(self, k: float):
        return self.unary(
            self.data**k,
            lambda g: g * k * self.data ** (k - 1) if k else np.zeros_like(g),
            "power",
        )

    def __matmul__(self, b):
        b = tensor(b)
        x = self.data
        y = b.data
        a = x[None, :] if x.ndim == 1 else x
        c = y[:, None] if y.ndim == 1 else y

        def expand(g):
            if y.ndim == 1:
                g = np.expand_dims(g, -1)
            if x.ndim == 1:
                g = np.expand_dims(g, -2)
            return g

        def right(g):
            v = a.swapaxes(-1, -2) @ expand(g)
            return v[..., 0] if y.ndim == 1 else v

        return Tensor(
            x @ y,
            edges=[(self, lambda g: expand(g) @ c.swapaxes(-1, -2)), (b, right)],
            op="matmul",
        )

    def __rmatmul__(self, b):
        return tensor(b) @ self

    def sum(self, axis=None, keepdims: bool = False):
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g, self.shape)

        return self.unary(self.data.sum(axis, keepdims=keepdims), back, "sum")

    def mean(self, axis=None, keepdims: bool = False):
        s = self.sum(axis, keepdims)
        return s * (s.data.size / self.data.size)

    def reshape(self, *shape):
        return self.unary(
            self.data.reshape(*shape), lambda g: g.reshape(self.shape), "reshape"
        )

    def transpose(self, axes=None):
        inverse = None if axes is None else np.argsort(np.array(axes) % self.data.ndim)
        return self.unary(
            self.data.transpose(axes), lambda g: g.transpose(inverse), "transpose"
        )

    @property
    def T(self):
        return self.transpose()

    def __getitem__(self, key):
        def back(g):
            out = np.zeros_like(self.data)
            np.add.at(out, key, g)
            return out

        return self.unary(self.data[key], back, "index")

    def relu(self, slope: float = 0):
        return self.unary(
            np.where(self.data > 0, self.data, self.data * slope),
            lambda g: g * np.where(self.data > 0, 1.0, slope),
            "relu",
        )

    def sigmoid(self):
        y = np.exp(-np.logaddexp(0.0, -self.data))
        return self.unary(y, lambda g: g * y * (1 - y), "sigmoid")

    def tanh(self):
        y = np.tanh(self.data)
        return self.unary(y, lambda g: g * (1 - y * y), "tanh")

    def exp(self):
        y = np.exp(self.data)
        return self.unary(y, lambda g: g * y, "exp")

    def log(self):
        return self.unary(np.log(self.data), lambda g: g / self.data, "log")

    def log_softmax(self, axis: int = -1):
        z = self - self.data.max(axis=axis, keepdims=True)
        return z - z.exp().sum(axis, True).log()

    def softmax(self, axis: int = -1):
        return self.log_softmax(axis).exp()


def concatenate(xs, axis: int = 0):
    cuts = np.cumsum([x.shape[axis] for x in xs])[:-1]
    return Tensor(
        np.concatenate([x.data for x in xs], axis),
        edges=[
            (x, lambda g, i=i: np.split(g, cuts, axis)[i]) for i, x in enumerate(xs)
        ],
        op="concat",
    )


def mse(x, y):
    return ((x - y) ** 2).mean()


def mae(x, y):
    z = x - y
    return z.unary(abs(z.data), lambda g: g * np.sign(z.data), "abs").mean()


def bce(x, y):
    """Binary cross entropy with logits."""
    return (
        x.unary(
            np.logaddexp(0, x.data), lambda g: g * x.sigmoid().data, "softplus"
        ).mean()
        - (x * y).mean()
    )


def nll(logp, y):
    return -logp[np.arange(len(y)), y].mean()


def cross_entropy(x, y):
    return nll(x.log_softmax(), y)


def gradcheck(fn, data, eps: float = 1e-6, tol: float = 1e-5):
    a = np.array(data, dtype=float)
    x = Tensor(a.copy(), True)
    fn(x).backward()
    ref = np.zeros_like(a)
    for idx in np.ndindex(a.shape):
        orig = a[idx]
        a[idx] = orig + eps
        hi = fn(Tensor(a)).data.copy()
        a[idx] = orig - eps
        lo = fn(Tensor(a)).data
        a[idx] = orig
        ref[idx] = (hi - lo) / (2 * eps)
    error = abs(x.grad - ref)
    return dict(
        absolute=float(error.max()),
        relative=float((error / (abs(x.grad) + abs(ref) + 1e-12)).max()),
        passed=bool(np.allclose(x.grad, ref, atol=tol, rtol=tol)),
    )


def command(action: str, seed: int = 42, **cfg):
    if action == "gradcheck":
        return gradcheck(lambda x: (x.tanh() ** 2).sum(), [-1.0, 0.2])
    if action == "inspect":
        return [x.op for x in (Tensor([1.0, 2.0], True) ** 2).sum().topo()]
    from .study import run

    return run(seed, action, **cfg)
