import torch


class GradientDescent:
    def __init__(self, tensorfn, lossfn, parametersfn):
        self.tensorfn = tensorfn
        self.lossfn = lossfn
        self.parametersfn = parametersfn
        self.learning_rate = 0.001
        self.error_threshold = 0.001

    def compute(self, inputs, expected_output):
        for _ in range(1000):
            output = self.tensorfn(inputs)
            loss = self.lossfn(output, expected_output)

            if loss <= self.error_threshold:
                break

            loss.backward()

            with torch.no_grad():
                parameters = self.parametersfn()
                for p in parameters:
                    p -= self.learning_rate * p.grad

                for p in parameters:
                    p.grad = None
