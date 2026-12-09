import torch

class Gravity2D(torch.nn.Module):

    def __init__(self,
        nx, nz,
        Lx, Lz,
        n_obs,
        z_obs,
        device,
    dtype=torch.float32):

        super().__init__()

        self.G = 6.674e-11
        self.nx = nx
        self.nz = nz

        self.Lx = Lx
        self.Lz = Lz

        self.dx = Lx / nx
        self.dz = Lz / nz

        self.n_obs = n_obs
        self.z_obs = z_obs

        self.device = device
        self.dtype = dtype

        self.x_cell = torch.linspace(
            self.dx/2, Lx-self.dx/2, nx,
            device=device, dtype=dtype
        )

        self.z_cell = torch.linspace(
            self.dz/2, Lz-self.dz/2, nz,
            device=device, dtype=dtype
        )

        self.x_obs = torch.linspace(
            self.dx/2, Lx-self.dx/2, n_obs,
            device=device, dtype=dtype
        )

        self.precompute()

    def precompute(self):

        dx2 = self.dx / 2
        dz2 = self.dz / 2

        x = self.x_obs.view(self.n_obs, 1, 1) \
            - self.x_cell.view(1, 1, self.nx)

        zc = self.z_cell.view(1, self.nz, 1)

        x1 = x - dx2
        x2 = x + dx2

        z1 = zc - dz2 - self.z_obs
        z2 = zc + dz2 - self.z_obs

        r11 = torch.sqrt(x1**2 + z1**2)
        r12 = torch.sqrt(x1**2 + z2**2)
        r21 = torch.sqrt(x2**2 + z1**2)
        r22 = torch.sqrt(x2**2 + z2**2)

        A = 2 * self.G * (
            x2 * torch.log(r22/r21)
            - x1 * torch.log(r12/r11)
            + z2 * (
                torch.atan2(x2, z2)
                - torch.atan2(x1, z2)
            )
            - z1 * (
                torch.atan2(x2, z1)
                - torch.atan2(x1, z1)
            )
        )

        self.A = A
        self.A_mat = A.reshape(self.n_obs, -1)

    def precompute_depth_weight(self, eps=1e-12):

        # 每个深度层的核敏感度
        sensitivity = torch.sqrt(
            torch.sum(self.A**2, dim=(0, 2))
        )

        weight_z = 1.0 / (sensitivity + eps)

        weight_z = weight_z / weight_z.max()

        self.std_A = weight_z[:, None].expand(
            self.nz, self.nx
        ).clone()

        self.weight_z = weight_z

        return self.std_A

    def forward(self, rho):

        rho_vec = rho.reshape(-1)

        g = torch.matmul(self.A_mat, rho_vec)

        return g
