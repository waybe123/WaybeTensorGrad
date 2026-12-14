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
