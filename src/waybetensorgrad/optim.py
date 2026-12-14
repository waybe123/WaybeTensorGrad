import numpy as np


class SGD:
    mode = "sgd"

    def __init__(
        self,
        params,
        lr: float = 0.001,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        alpha: float = 0.99,
    ):
        self.params = list(params)
        self.lr, self.mu, self.wd, self.betas, self.eps, self.alpha = (
            lr,
            momentum,
            weight_decay,
            betas,
            eps,
            alpha,
        )
        self.state = {
            i: [np.zeros_like(p.data), np.zeros_like(p.data), 0]
            for i, p in enumerate(self.params)
        }

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def state_dict(self):
        return {
            "_lr": self.lr,
            **{
                f"_{i}_{j}": v
                for i, row in self.state.items()
                for j, v in enumerate(row)
            },
        }

    def load(self, state):
        self.lr = float(state["_lr"])
        for i, row in self.state.items():
            for j in range(3):
                row[j] = state[f"_{i}_{j}"].copy()

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            m, v, t = self.state[i]
            t += 1
            g = p.grad
            if self.mode == "adamw":
                p.data *= 1 - self.lr * self.wd
            else:
                g = g + self.wd * p.data
            if self.mode == "sgd":
                m = self.mu * m + g
                update = m
            elif self.mode == "rms":
                v = self.alpha * v + (1 - self.alpha) * g * g
                update = g / (np.sqrt(v) + self.eps)
            else:
                a, b = self.betas
                m = a * m + (1 - a) * g
                v = b * v + (1 - b) * g * g
                update = (m / (1 - a**t)) / (np.sqrt(v / (1 - b**t)) + self.eps)
            p.data -= self.lr * update
            self.state[i] = [m, v, t]


class Adam(SGD):
    mode = "adam"


class AdamW(SGD):
    mode = "adamw"


class RMSProp(SGD):
    mode = "rms"
