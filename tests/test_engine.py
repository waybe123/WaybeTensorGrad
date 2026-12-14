import numpy as np
import pytest

import waybetensorgrad as g
from waybetensorgrad import optim
from waybetensorgrad.nn import Dropout, Linear, Sequential, Tanh


def test_shared():
    x = g.Tensor(2.0, True)
    a = x * x
    z = a * a + a
    z.backward(retain_graph=True)
    assert x.grad == 36
    z.backward()
    assert x.grad == 72
    with pytest.raises(RuntimeError):
        z.backward()


@pytest.mark.parametrize("shape", [(), (4,), (3, 4), (1, 3, 1), (2, 1, 4)])
def test_broadcast(shape):
    x = g.Tensor(np.ones(shape), True)
    (np.ones((2, 3, 4)) * x + x).sum().backward()
    assert x.grad.shape == shape and x.grad.sum() == 48


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.relu(0.1).sum(),
        lambda x: x.tanh().mean(),
        lambda x: x.sigmoid().sum(),
        lambda x: (x.softmax() ** 2).sum(),
        lambda x: g.cross_entropy(x, [1, 0]),
        lambda x: g.bce(x, np.eye(2)),
        lambda x: g.mae(x, 0),
        lambda x: g.mse(x, 1),
        lambda x: ((x + 1) / x).sum(),
        lambda x: g.concatenate([x, x.T]).reshape(-1)[[0, 1, 1, 6]].sum(),
    ],
)
def test_numerical(fn):
    assert g.gradcheck(fn, [[0.2, -0.4], [1.0, 3.0]])["passed"]


@pytest.mark.parametrize(
    "a,b", [((3,), (3,)), ((3,), (2, 3, 4)), ((2, 3, 4), (4,)), ((2, 3, 4), (4, 2))]
)
def test_matmul(a, b):
    torch = pytest.importorskip("torch")
    x, y = [g.Tensor(np.random.default_rng(42).normal(size=s), True) for s in [a, b]]
    u, v = [torch.tensor(t.data, requires_grad=True) for t in [x, y]]
    (x @ y).tanh().sum().backward()
    (u @ v).tanh().sum().backward()
    assert np.allclose(u.grad.numpy(), x.grad) and np.allclose(v.grad.numpy(), y.grad)


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW", "RMSProp"])
def test_optim(name):
    torch = pytest.importorskip("torch")
    x = g.Tensor([0.5, -0.4], True)
    t = torch.tensor(x.data, requires_grad=True)
    kwargs = {"lr": 0.03, "weight_decay": 0.1}
    if name == "SGD":
        kwargs["momentum"] = 0.8
    a = getattr(optim, name)([x], **kwargs)
    b = getattr(torch.optim, "RMSprop" if name == "RMSProp" else name)([t], **kwargs)
    for _ in range(4):
        a.zero_grad()
        b.zero_grad()
        (x**2).sum().backward()
        (t**2).sum().backward()
        a.step()
        b.step()
    assert np.allclose(x.data, t.detach().numpy())


def test_state(tmp_path):
    m = Sequential(
        Linear(2, 3, 42), Tanh(), Sequential(Linear(3, 1, 43), Dropout(seed=1))
    )
    assert len(m.parameters()) == 4
    m.eval()
    x = np.ones((4, 2))
    ref = m(x).data
    opt = optim.Adam(m.parameters())
    path = tmp_path / "weights.npz"
    m.save(path, opt)
    m(x).sum().backward()
    opt.step()
    assert not np.allclose(m(x).data, ref)
    m.load(path, opt)
    assert np.array_equal(m(x).data, ref)
    assert not np.array_equal(m.train()(x).data, ref)


def test_training():
    assert g.command("demo", epochs=20)["xor"]["validation_accuracy"] > 0.9


def test_reference():
    torch = pytest.importorskip("torch")
    m = Linear(2, 3, 42)
    x = np.array([[1.0, -2.0], [3.0, 2.0]])
    w = torch.tensor(m.weight.data, requires_grad=True)
    z = torch.nn.functional.cross_entropy(torch.tensor(x) @ w, torch.tensor([0, 1]))
    loss = g.cross_entropy(m(x), [0, 1])
    z.backward()
    loss.backward()
    assert np.allclose(m.weight.grad, w.grad.numpy()) and np.allclose(
        loss.data, z.item()
    )
