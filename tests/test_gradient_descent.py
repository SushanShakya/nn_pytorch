import torch
from unittest import TestCase
from src.neuron import Neuron
from src.gradient_descent import GradientDescent


class TestGradientDescent(TestCase):
    def test_create(self):
        n = Neuron(3)
        inputs = [1, 2, 3]

        def lossfn(output: torch.Tensor, expected_output: list):
            return (output - expected_output).pow(2).sum()

        def parametersfn():
            return []

        GradientDescent(tensorfn=n.compute, lossfn=lossfn, parametersfn=parametersfn)

    def test_compute(self):
        n = Neuron(3)
        inputs = [1, 2, 3]
        expected_output = 10

        def lossfn(output: torch.Tensor, expected_output):
            return (output - expected_output).pow(2).sum()

        g = GradientDescent(
            tensorfn=n.compute,
            lossfn=lossfn,
            parametersfn=n.parameters,
        )
        g.compute(inputs, expected_output)

        print(n.compute(inputs))
        print(n.parameters())
