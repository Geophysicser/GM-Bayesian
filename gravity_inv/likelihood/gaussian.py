import torch


class GaussianLikelihood:

    def __init__(self, data, std):
        self.data = data
        self.std = std

    def __call__(self, prediction):
        residual = (prediction - self.data) / self.std

        return torch.sum(residual ** 2)