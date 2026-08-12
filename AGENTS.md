# Repository: Inventory-Based Market-Making Theory Reproduction

## Project Overview
Reproduction of Avellaneda-Stoikov (2008) style market-making model with three experiments:
- Exp 1: Symbolic formula verification using sympy
- Exp 2: Monte Carlo simulation comparing inventory-aware vs symmetric strategies
- Exp 3: Robustness study for implementation ambiguities

## Key Parameters (Paper Values)
- S0=100, T=1, sigma=2, dt=0.005, A=140, k=1.5, q0=0, X0=0
- gamma values tested: {0.01, 0.1, 0.5}
- n_sims=1000 paths per gamma

## Architecture Notes
- src/theory.py: Pure sympy symbolic derivations
- src/config.py: SimConfig dataclass with all parameters
- src/strategies.py: Pure functions for quoting rules
- src/simulator.py: Monte Carlo engine with diagnostics
- exp/run_exp*.py: Experiment runners that save plots/CSV to results/
- tests/: Pytest tests validating theory and simulation mechanics

## No External Data
No real market data is downloaded. All simulations use synthetic mid-price paths:
S_{t+dt} = S_t + epsilon*sigma*sqrt(dt), epsilon in {-1, +1} with equal probability.

## Fill Model
Primary: Bernoulli fills with probability lambda*dt where lambda=A*exp(-k*delta).
Alternatives tested in Exp 3: clipped Bernoulli, exact Poisson.

## Common Random Numbers
run_monte_carlo_paired() uses common random numbers across strategies for variance reduction.

## Results
See results/RESULTS.md for experiment findings.
