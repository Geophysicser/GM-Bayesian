import numpy as np
import torch
import pyro
import pyro.distributions as dist

from ..regularization.regularization import loss_grad


def model_mixL1(
    g_obs,
    grav,
    std_B,
    std_data,
    lam1=5e-3,
    lam2=1e-3,
    alpha=1.0,
):
    """
    L2 + L1 概率模型

    Parameters
    ----------
    g_obs : torch.Tensor
        观测重力数据，单位 mGal。

    grav : Gravity3D
        重力正演模型。

    std_B : torch.Tensor
        自适应先验标准差。

    std_data : torch.Tensor or float
        数据噪声标准差。

    lam1 : float
        L2 先验强度。

    lam2 : float
        L1 约束强度。

    alpha : float
        L2 先验缩放参数。
    """

    nz, ny, nx = grav.nz, grav.ny, grav.nx

    # L2 / Gaussian prior
    sigma = std_B / np.sqrt(alpha * lam1)

    rho = pyro.sample(
        "rho",
        dist.Normal(
            torch.zeros(
                (nz, ny, nx),
                device=g_obs.device,
                dtype=g_obs.dtype,
            ),
            sigma,
        ).to_event(3),
    )

    # L1 penalty
    pyro.factor(
        "laplace_loss",
        -lam2 * (rho / std_B**2).abs().sum(),
    )

    # Forward
    g_pred = grav(rho) * 1e5

    # Likelihood
    pyro.sample(
        "obs",
        dist.Normal(
            g_pred,
            std_data,
        ).to_event(1),
        obs=g_obs,
    )


def model_mixL2(
    g_obs,
    grav,
    std_B,
    std_data,
    dx,
    dy,
    dz,
    lam1=5e-3,
    lam2=1e-3,
    rho_ub=820.0,
    rho_lb=-580.0,
    constraint_weight=1e6,
):
    """
    L1 + TV 概率模型，并加入软上下界约束。

    Parameters
    ----------
    g_obs : torch.Tensor
        观测重力数据，单位 mGal。

    grav : Gravity3D
        重力正演模型。

    std_B : torch.Tensor
        自适应先验标准差。

    std_data : torch.Tensor or float
        数据噪声标准差。

    dx : float
        x 方向网格间距。

    dy : float
        y 方向网格间距。

    dz : float
        z 方向网格间距。

    lam1 : float
        L1 先验强度。

    lam2 : float
        TV 约束强度。

    rho_ub : float
        密度上界。

    rho_lb : float
        密度下界。

    constraint_weight : float
        软边界惩罚系数。
    """

    nz, ny, nx = grav.nz, grav.ny, grav.nx

    # L1 / Laplace prior
    rho = pyro.sample(
        "rho",
        dist.Laplace(
            torch.zeros(
                (nz, ny, nx),
                device=g_obs.device,
                dtype=g_obs.dtype,
            ),
            std_B / lam1,
        ).to_event(3),
    )

    # TV penalty
    pyro.factor(
        "grad_loss",
        -loss_grad(
            rho / std_B,
            lam2,
            dx,
            dy,
            dz,
            p=1.0,
        ),
    )

    # Upper bound constraint
    violation = torch.relu(rho - rho_ub)
    ub_penalty = constraint_weight * (violation ** 2).sum()

    pyro.factor(
        "ub_constraint",
        -ub_penalty,
    )

    # Lower bound constraint
    violation = torch.relu(rho_lb - rho)
    lb_penalty = constraint_weight * (violation ** 2).sum()

    pyro.factor(
        "lb_constraint",
        -lb_penalty,
    )

    # Forward
    g_pred = grav(rho) * 1e5

    # Likelihood
    pyro.sample(
        "obs",
        dist.Normal(
            g_pred,
            std_data,
        ).to_event(1),
        obs=g_obs,
    )