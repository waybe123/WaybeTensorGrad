![Symbol](docs/logo.svg)
# WaybeTensorGrad

A NumPy-based deep learning engine built from scratch, featuring reverse-mode automatic differentiation, dynamic computational graphs, neural network modules, and numerical gradient validation.

## Install

Tested locally on Windows 11 x64 with CPython 3.12.16. Python 3.10 and 3.11 are targets only. Use a dedicated environment.

```sh
python -m pip install "git+https://github.com/waybe123/WaybeTensorGrad.git@v1.0.0"
waybetensorgrad --help
```

For experiments clone the repository and run `python -m pip install -e ".[dev,extras]"`. See [API](docs/API.md), [dependency notes](THIRD_PARTY.md) and [raw measurements](benchmarks/summary.json). Reproduce tests with `pytest --cov=waybetensorgrad`.

## Python example

```python
from waybetensorgrad import Tensor, cross_entropy
from waybetensorgrad.nn import Linear, Sequential, Tanh
from waybetensorgrad.optim import Adam

model = Sequential(Linear(2, 8, 42), Tanh(), Linear(8, 2, 43))
optimizer = Adam(model.parameters(), lr=0.01)
inputs = Tensor([[1.0, 0.0], [0.0, 1.0]])
optimizer.zero_grad()
loss = cross_entropy(model(inputs), [0, 1])
loss.backward()
optimizer.step()
print(loss.data)
```

## Reverse-mode differentiation

```mermaid
flowchart LR
 X --> Matmul
 W --> Matmul --> Add
 Bias --> Add --> Tanh --> Loss
 Loss -. gradients .-> Tanh
 Tanh -. gradients .-> Add
 Add -. reduction .-> Bias
 Add -. gradients .-> Matmul
 Matmul -. gradients .-> W
```

NumPy is the only core dependency. Each operation records parent-specific vector-Jacobian products. For Z = AB and incoming G, the two products are G Bᵀ and Aᵀ G. Gradients sum at shared nodes. Singleton and added axes reduce back to the parent shape. backward releases graph edges by default. Use retain_graph=True for another pass. Clear accumulated gradients explicitly and avoid in-place mutations before backward.

Use `waybetensorgrad demo`, `waybetensorgrad inspect` or `waybetensorgrad gradcheck`. Install extras for `waybetensorgrad train --config configs/example.json` and `waybetensorgrad benchmark`. Run `python benchmarks/run.py` followed by `python benchmarks/plot.py` to reproduce the figures. Use matching module definitions and optimizer options with NPZ checkpoints. They include a JSON shape manifest, moments, steps and learning rate. Dropout random state is external.

## Local training

![Training and validation](docs/curves.png)

100 epochs of Adam, seed 42, random 80/20 split, training-only standardization. Linear regression on noiseless data reached validation MSE 5.80e−21. Noisy XOR reached 100% validation accuracy and 0.000396 cross entropy. Iris reached 98.33% training and 96.67% validation accuracy (29/30), validation cross entropy 0.05347.

## CPU reference

For sum(tanh(XW)) with 64×32 inputs and 32×16 weights in float64, median microseconds over 101 calls were as follows.

| Engine | Forward | Backward |
|---|---:|---:|
| NumPy | 14.4 | — |
| WaybeTensorGrad | 18.8 | 29.9 |
| PyTorch | 18.6 | 34.7 |

An Adam step averaged 89.7 µs including gradient reset, forward and backward. Weight gradients differed from PyTorch by at most 2.89e−15. Central differences for cross entropy gave maximum absolute error 7.82e−11 at epsilon 1e−6. Avoid checking at kinks. Reference code is confined to tests and the optional timing experiment. Peak process memory includes PyTorch. Small CPU timings do not predict large-model performance.

Educational scope includes real-valued tensors, scalar powers, first derivatives and batch-first classification losses. BCE expects logits. No CUDA, convolution, higher derivatives or automatic parameter version checks.
