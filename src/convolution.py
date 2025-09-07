import torch.nn.functional as F
import torch


class Convolution:
    def __init__(self, input, kernel):
        self.input = input
        self.kernel = kernel

    def padded_input(self):
        s = self.kernel.shape
        h = s[0]
        w = s[1]

        padx = (h - 1) // 2
        pady = (w - 1) // 2

        return F.pad(self.input, (padx, padx, pady, pady), mode="constant", value=0)

    def manual_compute(self):
        padded = self.padded_input()
        s = self.kernel.shape
        h = s[0]
        w = s[1]

        matrix = []

        for j in range(self.input.shape[1]):
            row = []
            for i in range(self.input.shape[0]):
                section = padded[j : j + h, i : w + i]
                output = sum((section * self.kernel).flatten())
                row.append(output)

            matrix.append(row)

        res = torch.tensor(matrix)
        return res

    def __reshape(self, x):
        return x.reshape(1, 1, x.shape[0], x.shape[1])

    def compute(self):
        return F.conv2d(
            self.__reshape(self.input),
            self.__reshape(self.kernel),
            padding=1,
        )[0, 0]
