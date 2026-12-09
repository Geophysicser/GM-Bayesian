import torch

class Gravity3D(torch.nn.Module):

    # def __init__(self,
    #              nx=40, ny=30, nz=25,
    #              Lx=800, Ly=600, Lz=500,
    #              nx_obs=40, ny_obs=30,
    #              z_obs=0,
    #              device="cuda",
    #              dtype=torch.float32):
    def __init__(self,
                 nx, ny, nz,
                 Lx, Ly, Lz,
                 nx_obs, ny_obs,
                 z_obs,
                 device,
                 dtype=torch.float32):

        super().__init__()

        self.device = torch.device(device)
        self.dtype = dtype

        self.G = 6.674e-11

        #  网格参数
        self.nx, self.ny, self.nz = nx, ny, nz
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        self.dx = Lx / nx
        self.dy = Ly / ny
        self.dz = Lz / nz

        #  cell边界 
        x = torch.linspace(0, Lx, nx+1, device=self.device, dtype=self.dtype)
        y = torch.linspace(0, Ly, ny+1, device=self.device, dtype=self.dtype)
        z = torch.linspace(0, Lz, nz+1, device=self.device, dtype=self.dtype)

        self.x1 = x[:-1]
        self.x2 = x[1:]

        self.y1 = y[:-1]
        self.y2 = y[1:]

        self.z1 = z[:-1]
        self.z2 = z[1:]

        #  观测点 
        x_obs = torch.linspace(self.dx/2, Lx-self.dx/2, nx_obs,
                               device=self.device, dtype=self.dtype)

        y_obs = torch.linspace(self.dy/2, Ly-self.dy/2, ny_obs,
                               device=self.device, dtype=self.dtype)

        Xo, Yo = torch.meshgrid(x_obs, y_obs, indexing="xy")

        self.x_obs = Xo.reshape(-1)
        self.y_obs = Yo.reshape(-1)

        self.n_obs = self.x_obs.shape[0]

        self.z_obs = z_obs

        # 预计算 kernel
        self.precompute_kernel()

    def precompute_kernel(self):

        x_obs = self.x_obs[:, None, None, None]
        y_obs = self.y_obs[:, None, None, None]

        x1 = self.x1[None, None, None, :]
        x2 = self.x2[None, None, None, :]

        y1 = self.y1[None, None, :, None]
        y2 = self.y2[None, None, :, None]

        z1 = self.z1[None, :, None, None]
        z2 = self.z2[None, :, None, None]

        X = [x_obs - x1, x_obs - x2]
        Y = [y_obs - y1, y_obs - y2]
        Z = [z1 - self.z_obs, z2 - self.z_obs]

        kernel = 0

        for i in range(2):
            for j in range(2):
                for k in range(2):

                    x = X[i]
                    y = Y[j]
                    z = Z[k]

                    r = torch.sqrt(x*x + y*y + z*z)

                    term = (
                        x * torch.log(y + r)
                        + y * torch.log(x + r)
                        - z * torch.atan2(x*y, z*r)
                    )

                    kernel += ((-1)**(i+j+k)) * term

        self.kernel = self.G * kernel

    @torch.no_grad()
    def precompute_depth_weight(self, eps=0, normalize=True):
        """
        计算 std = diag(A^T A)^(-1/2)
        形状: (nz, nx)
        """
        # diag(A^T A) = sum over observations
        ata_diag = torch.sum(self.kernel ** 2, dim=0)  # (nz, nx)

        std_A = 1.0 / torch.sqrt(ata_diag + eps)

        std_A = std_A / std_A.max()

        # 注册为 buffer：不进优化、不进梯度、自动上 device
        self.register_buffer("std_A", std_A)

    def forward(self, rho):
        """
        rho : (nz, ny, nx)  kg/m^3
        """
        rho = rho.to(self.kernel.device)
        g = torch.sum(self.kernel * rho[None,:,:,:], dim=(1,2,3))

        return g