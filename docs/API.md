# Call signatures

## cli

- `main()` 

## nn

- `Parameter.__init__(self, data)` 

- `Module.named_parameters(self)` 

- `Module.parameters(self)` 

- `Module.train(self, mode: bool=True)` 

- `Module.eval(self)` 

- `Module.state_dict(self)` 

- `Module.save(self, path: str, optimizer=None)` 

- `Module.load(self, path: str, optimizer=None)` 

- `initialize(n: int, m: int, kind: str='xavier', seed=None)` 

- `Linear.__init__(self, n: int, m: int, seed=None, init: str='xavier')` 

- `Linear.forward(self, x)` 

- `Sequential.__init__(self, *layers)` 

- `Sequential.forward(self, x)` 

- `ReLU.forward(self, x)` 

- `Sigmoid.forward(self, x)` 

- `Tanh.forward(self, x)` 

- `Dropout.__init__(self, p: float=0.5, seed=None)` 

- `Dropout.forward(self, x)` 

- `fit(model, optimizer, x, y, loss, validation, epochs: int=100, batch: int=32, clip: float=5.0, decay: float=1.0, seed: int=42)` 

## optim

- `SGD.__init__(self, params, lr: float=0.001, momentum: float=0.0, weight_decay: float=0.0, betas=(0.9, 0.999), eps: float=1e-08, alpha: float=0.99)` 

- `SGD.zero_grad(self)` 

- `SGD.state_dict(self)` 

- `SGD.load(self, state)` 

- `SGD.step(self)` 

## study

- `performance(seed: int)` 

- `run(seed: int=42, action: str='benchmark', epochs: int=100)` 

## __init__

- `reduce_to(g, shape)` 

- `tensor(x)` 

- `Tensor.__init__(self, data, requires_grad: bool=False, edges=(), op: str='leaf')` 

- `Tensor.shape(self)` 

- `Tensor.dtype(self)` 

- `Tensor.topo(self)` 

- `Tensor.backward(self, gradient=None, retain_graph: bool=False)` 

- `Tensor.unary(self, value, fn, op)` 

- `Tensor.sum(self, axis=None, keepdims: bool=False)` 

- `Tensor.mean(self, axis=None, keepdims: bool=False)` 

- `Tensor.reshape(self, *shape)` 

- `Tensor.transpose(self, axes=None)` 

- `Tensor.T(self)` 

- `Tensor.relu(self, slope: float=0)` 

- `Tensor.sigmoid(self)` 

- `Tensor.tanh(self)` 

- `Tensor.exp(self)` 

- `Tensor.log(self)` 

- `Tensor.log_softmax(self, axis: int=-1)` 

- `Tensor.softmax(self, axis: int=-1)` 

- `concatenate(xs, axis: int=0)` 

- `mse(x, y)` 

- `mae(x, y)` 

- `bce(x, y)` Binary cross entropy with logits.

- `nll(logp, y)` 

- `cross_entropy(x, y)` 

- `gradcheck(fn, data, eps: float=1e-06, tol: float=1e-05)` 

- `command(action: str, seed: int=42, **cfg)`
