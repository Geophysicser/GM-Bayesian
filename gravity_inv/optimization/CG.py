import torch


class ConjugateGradient:
    """
    非线性共轭梯度优化器

    通过自动微分计算目标函数梯度，
    最小化任意可微标量目标函数。
    """

    def __init__(self, max_iter=100, alpha=5.0, min_alpha=1e-12):
        self.max_iter = max_iter
        self.alpha = alpha
        self.min_alpha = min_alpha

    def minimize(self, objective, x):
        """
        参数
        ----------
        objective : callable
            输入 x，返回标量目标函数。

        x : torch.Tensor
            待优化变量。

        返回
        ----------
        x : torch.Tensor
            优化后的模型。
        """

        x = x.detach().clone().requires_grad_(True)

        # 初始梯度
        loss = objective(x)
        loss.backward()

        g = x.grad.clone()
        d = -g

        for _ in range(self.max_iter):

            alpha = self.alpha

            # Armijo-like 简单回溯线搜索
            while True:

                with torch.no_grad():
                    x_new = x + alpha * d

                x_new = x_new.detach().clone().requires_grad_(True)

                loss_new = objective(x_new)

                if loss_new <= loss:
                    break

                alpha *= 0.5

                if alpha < self.min_alpha:
                    break

            x = x_new
            loss = loss_new

            # 新梯度
            x.grad = None
            loss.backward()

            g_new = x.grad.clone()

            # Fletcher-Reeves
            beta = (
                torch.sum(g_new ** 2)
                / (torch.sum(g ** 2) + 1e-30)
            )

            d = -g_new + beta * d

            g = g_new

        return x.detach()