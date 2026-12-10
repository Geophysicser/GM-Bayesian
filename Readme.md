# GM-Bayesian

**A PyTorch-based Bayesian Gravity Inversion Toolbox**

GM-Bayesian is an open-source Python toolbox for gravity forward modeling and Bayesian inversion. Built on **PyTorch** and **Pyro**, it provides differentiable gravity forward operators, flexible regularization functions, gradient-based optimization, and probabilistic models for uncertainty-aware inversion.

The toolbox is designed for geophysical applications involving the recovery of subsurface density distributions from gravity observations. Its modular structure allows users to construct and customize inversion workflows by combining forward modeling, data likelihoods, regularization, and Bayesian inference.

## Features

- **2D and 3D gravity forward modeling:** Compute gravity responses from subsurface density distributions using analytical forward operators.
- **Automatic differentiation:** Implemented with PyTorch, enabling efficient gradient computation and integration with gradient-based optimization and probabilistic inference.
- **Flexible regularization:** Supports Lp model regularization and gradient-based regularization, including total variation (TV)-type constraints.
- **Gradient-based optimization:** Includes a nonlinear conjugate gradient optimizer with automatic differentiation.
- **Bayesian inversion:** Provides Pyro-based probabilistic models incorporating prior information, gravity observations, and regularization constraints.
- **Depth weighting:** Includes a utility for constructing spatially varying depth-dependent weighting parameters.
- **GPU acceleration:** Supports both CPU and CUDA-enabled GPU computation.

## Repository Structure

```text
GM-Bayesian/
│
├── gravity_inv/
│   ├── forward/
│   │   ├── grav2D.py
│   │   └── grav3D.py
│   │
│   ├── likelihood/
│   │   └── gaussian.py
│   │
│   ├── regularization/
│   │   └── regularization.py
│   │
│   ├── optimization/
│   │   └── CG.py
│   │
│   ├── inference/
│   │   └── pyro_model.py
│   │
│   ├── utils/
│   │   └── depth_weight.py
│   │
│   └── __init__.py
│
├── main.ipynb
├── environment.yml
├── LICENSE
└── README.md
```

### Module Description

| Module | Description |
|---|---|
| `forward/grav2D.py` | 2D gravity forward modeling |
| `forward/grav3D.py` | 3D gravity forward modeling |
| `likelihood/gaussian.py` | Gaussian data misfit function |
| `regularization/regularization.py` | Lp model and gradient-based regularization |
| `optimization/CG.py` | Nonlinear conjugate gradient optimization |
| `inference/pyro_model.py` | Bayesian gravity inversion models implemented with Pyro |
| `utils/depth_weight.py` | 3D depth-weighting utilities |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Geophysicser/GM-Bayesian.git
cd GM-Bayesian
```

### 2. Create the environment

The repository provides an `environment.yml` file containing the dependencies used in the development environment.

```bash
conda env create -f environment.yml
conda activate torch-pyro-fwi
```

The provided environment is based on Python 3.9, PyTorch 2.8.0, CUDA 12.6, and Pyro 1.9.1.

If you are using a different operating system or CUDA configuration, you may need to adjust the environment configuration accordingly.

## Quick Start

The following example illustrates how to initialize a 3D gravity forward model and calculate the gravity response of a density model.

```python
import torch
from gravity_inv.forward.grav3D import Gravity3D

# Select computational device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize the 3D gravity forward model
grav = Gravity3D(
    nx=35,
    ny=35,
    nz=20,
    Lx=140e3,
    Ly=140e3,
    Lz=40e3,
    nx_obs=35,
    ny_obs=35,
    z_obs=1e3,
    device=device,
    dtype=torch.float32,
)

# Define a density model (kg/m^3)
rho = torch.zeros(
    (20, 35, 35),
    device=device,
    dtype=torch.float32,
)

# Calculate gravity response
g_pred = grav(rho)

# Convert from SI gravity units to mGal
g_pred_mgal = g_pred * 1e5

print(g_pred_mgal.shape)
```

The density model is defined on a regular 3D grid, and the forward operator returns gravity observations at the specified observation locations.

## Bayesian Inversion

GM-Bayesian provides probabilistic gravity inversion models implemented using Pyro.

Two model formulations are currently included:

### 1. `model_mixL1`

A probabilistic model combining a Gaussian prior with an additional L1 penalty factor and a Gaussian observational likelihood.

```python
from gravity_inv.inference.pyro_model import model_mixL1
```

### 2. `model_mixL2`

A probabilistic model incorporating:

- A Laplace prior on the density model;
- A total variation (TV) regularization term;
- Optional soft upper and lower bounds on density;
- A Gaussian observational likelihood.

```python
from gravity_inv.inference.pyro_model import model_mixL2
```

These models can be used with Pyro inference algorithms, such as Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS).

For example:

```python
import pyro
from pyro.infer import MCMC, NUTS

nuts_kernel = NUTS(
    model_mixL2,
    target_accept_prob=0.8,
    max_tree_depth=10,
)

mcmc = MCMC(
    nuts_kernel,
    num_samples=1000,
    warmup_steps=500,
)

mcmc.run(
    g_obs,
    grav,
    std_B,
    std_data,
    dx,
    dy,
    dz,
)
```

Here, `g_obs` denotes the observed gravity data, `grav` is the forward operator, `std_B` specifies the spatially varying prior scale, and `std_data` represents the observational noise standard deviation.

The example illustrates the Pyro interface; the prior parameters, regularization strengths, and sampling configuration should be adjusted for the specific inversion problem.

## Example

The repository includes `main.ipynb`, which demonstrates a complete gravity inversion workflow, including:

1. Initialization of a 3D gravity forward model;
2. Construction of synthetic density models and gravity observations;
3. Definition of regularization terms and data misfit functions;
4. Gradient-based optimization using nonlinear conjugate gradients;
5. Bayesian inversion using Pyro and NUTS;
6. Posterior analysis and visualization.

Users are encouraged to start with this notebook to understand the implementation and customize the inversion workflow for their own applications.

## Computational Requirements

| Component | Configuration |
|---|---|
| Programming language | Python 3.9 |
| Automatic differentiation | PyTorch |
| Bayesian inference | Pyro |
| Numerical computation | NumPy, SciPy |
| Visualization | Matplotlib |
| Acceleration | CUDA (optional) |

GPU acceleration is recommended for large-scale 3D inversion problems, particularly when performing Bayesian sampling.

## License

This project is distributed under the [MIT License](LICENSE).

## Citation

If you use GM-Bayesian in your research, please cite this repository:

**GM-Bayesian: A PyTorch-based Bayesian Gravity Inversion Toolbox.**

Repository: https://github.com/Geophysicser/GM-Bayesian

**An shuhao,  Zhang huai,  Guo Yicun,  Wang Yubo,  Li haifeng,  Peng yangdong. Hamiltonian Monte Carlo gravity inversion based on Gaussian mixture model. Chinese Journal of Geophysics (in Chinese), doi: 10.6038/cjg2026U0220**

## Acknowledgments

This software was developed for geophysical gravity modeling and Bayesian inversion research. We would like to thank the researchers at the State Key Laboratory of Earth System Numerical Modeling and Application and WSGRI Engineering & Surveying Incorporation Limited for their valuable support and contributions.

## Contact

For questions, bug reports, or suggestions, please open an issue in this GitHub repository or contact the repository maintainers.
