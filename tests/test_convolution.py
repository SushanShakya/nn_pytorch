from unittest import TestCase
import torch

from src.convolution import Convolution


class TestConvolution(TestCase):

    def setUp(self):
        self.input = torch.rand((10, 10))
        self.kernel = torch.ones((3, 3))

    def __create(self):
        return Convolution(self.input, self.kernel)

    def test_create(self):
        self.__create()

    def test_padding(self):
        c = self.__create()
        padding = c.padded_input()

        self.assertEqual(padding.shape, (12, 12))

    def test_compute(self):
        c = self.__create()
        output = c.manual_compute()
        output2 = c.compute()

        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.shape, self.input.shape)
        self.assertTrue(torch.allclose(output, output2))
