import torch
from unittest import TestCase
import numpy as np


class TestTensors(TestCase):

    def pretty_print(self, value, title=""):
        print()
        print(f"-- {title} --")
        print(value)
        print()

    def test_create(self):
        data = [[1, 2], [3, 4]]
        data2 = np.array(data)

        tensor = torch.tensor(data)
        self.assertIsInstance(tensor, torch.Tensor)

        tensor2 = torch.tensor(data2)
        self.assertIsInstance(tensor2, torch.Tensor)

    def test_create_from_shape(self):
        shape = (2, 3)  # (row, column)
        tensor = torch.ones(shape)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape, shape)

    def test_cuda_available(self):
        self.pretty_print(torch.cuda.is_available(), title="Cuda Status")

    def test_column_modification(self):
        tensor = torch.rand(10, 3)
        tensor[:, 1] = 1
        self.pretty_print(tensor, title="Column Modification")

    def test_row_modification(self):
        tensor = torch.rand(3, 2)
        tensor[0, :] = 10
        self.pretty_print(tensor, title="Row Modification")

    def test_tensor_concat(self):
        tensor = torch.rand(3, 2)
        tensor1 = torch.rand(3, 2)

        self.pretty_print(tensor, title="Tensor 1")
        self.pretty_print(tensor1, title="Tensor 2")
        self.pretty_print(torch.cat([tensor, tensor1]), title="Concat Dim 0")
        self.pretty_print(torch.cat([tensor, tensor1], dim=1), title="Concat Dim 1")
