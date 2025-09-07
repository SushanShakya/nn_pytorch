from unittest import TestCase
from src.neuron import Neuron
import torch


class TestNeuron(TestCase):

    def test_create(self):
        n = Neuron(3)
        self.assertEqual(len(n.weights), 3)
        self.assertIsInstance(n.bias, torch.Tensor)

    def test_compute(self):
        n = Neuron(3)
        output = n.compute([1, 2, 3])
        self.assertEqual(output.shape, ())
        self.assertIsInstance(output, torch.Tensor)
        self.assertGreaterEqual(output, 0)
