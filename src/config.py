from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class SimConfig:
    # Fixed parameters from paper
    S0: float = 100.0       # Initial mid-price
    T: float = 1.0          # Terminal horizon
    sigma: float = 2.0      # Volatility
    dt: float = 0.005       # Time step
    A: float = 140.0        # Intensity amplitude
    k: float = 1.5          # Intensity decay
    q0: int = 0             # Initial inventory
    X0: float = 0.0         # Initial cash
    n_sims: int = 1000      # Monte Carlo paths
    gamma_values: List[float] = field(default_factory=lambda: [0.01, 0.1, 0.5])

    @property
    def n_steps(self) -> int:
        return int(self.T / self.dt)  # 200

    @property
    def time_grid(self) -> np.ndarray:
        return np.linspace(0, self.T, self.n_steps + 1)
