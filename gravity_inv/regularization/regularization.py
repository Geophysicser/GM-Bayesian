import torch


def loss_model(rho, lam1, p=1.0):
    """
    Lp 模型正则化。

    Parameters
    ----------
    rho : torch.Tensor
        模型参数，shape: (nz, ny, nx)

    lam1 : float
        正则化系数。

    p : float, default=1.0
        Lp 范数的指数。

    Returns
    -------
    torch.Tensor
        模型正则化项。
    """
    m = rho.reshape(-1)

    reg = torch.sum(torch.abs(m) ** p)

    return lam1 * reg


def loss_grad(
    rho,
    lam2,
    dx,
    dy,
    dz,
    p=1.0,
):
    """
    TV / 梯度正则化。

    Parameters
    ----------
    rho : torch.Tensor
        模型参数，shape: (nz, ny, nx)

    lam2 : float
        梯度正则化系数。

    dx, dy, dz : float
        三个方向的网格间距。

    p : float, default=1.0
        梯度范数的指数。

    Returns
    -------
    torch.Tensor
        梯度正则化项。
    """
    gx = torch.zeros_like(rho)
    gy = torch.zeros_like(rho)
    gz = torch.zeros_like(rho)

    gx[:-1] = (rho[1:] - rho[:-1]) / dx
    gy[:, :-1] = (rho[:, 1:] - rho[:, :-1]) / dy
    gz[:, :, :-1] = (rho[:, :, 1:] - rho[:, :, :-1]) / dz

    reg = (torch.sqrt(gx**2 + gy**2 + gz**2 + 1e-12) ** p).sum()

    #reg = (torch.abs(gx)**p+ torch.abs(gy)**p+ torch.abs(gz)**p).sum()

    return lam2 * reg