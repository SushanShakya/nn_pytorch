import torch


class Neuron:
    def __init__(self, n):
        self.n = n
        self.bias = torch.rand((), requires_grad=True)
        self.weights = [torch.rand((), requires_grad=True) for _ in range(n)]

    def parameters(self):
        return [self.bias, *self.weights]

    def compute(self, inputs):
        l1 = self.bias + sum(map(lambda a: a[0] * a[1], zip(inputs, self.weights)))
        if l1 < 0:
            return torch.tensor([0])

        return l1
