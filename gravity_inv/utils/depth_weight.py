import torch


def depweight_std3D(z_cell, ny, nx, alpha, beta, z0):
    """
    生成 3D 深度加权标准差张量。

    Parameters
    ----------
    z_cell : torch.Tensor
        每个 cell 的中心深度，shape: (nz,)

    ny, nx : int
        模型网格尺寸。

    alpha, beta, z0 : float
        深度加权参数。

    Returns
    -------
    torch.Tensor
        深度加权标准差，shape: (nz, ny, nx)
    """
    std_z = ((z_cell + z0) ** beta) / alpha

    std = std_z[:, None, None].expand(-1, ny, nx)

    return std