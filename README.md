# Inventory-Based Market-Making Theory: Formula Reproduction & Monte Carlo Simulation

Reproduction of the Avellaneda-Stoikov style inventory-aware market-making model,
including symbolic derivation of theoretical formulas and Monte Carlo simulation
comparisons between inventory-aware and symmetric quoting strategies.

## Project Structure

```
repo/
├── data/                # Data directory (not used - purely synthetic)
├── src/                 # Core implementation
│   ├── theory.py        # Symbolic formula derivation (Exp 1)
│   ├── config.py        # Simulation parameters
│   ├── strategies.py    # Quoting strategy functions
│   └── simulator.py     # Monte Carlo simulation engine
├── exp/                 # Experiment scripts
│   ├── run_exp1.py      # Formula verification experiment
│   ├── run_exp2.py      # Monte Carlo comparison experiment
│   └── run_exp3.py      # Robustness study experiment
├── tests/               # Pytest tests
├── results/             # Output artifacts
│   └── RESULTS.md       # Summary of findings
└── README.md
```

## Experiments

### Exp 1: Symbolic Formula Reproduction
Verifies closed-form finite-horizon and infinite-horizon reservation prices,
HJB reduction, exponential-intensity specialization, and asymptotic quoting rules.

### Exp 2: Monte Carlo Simulation
Compares inventory-aware vs symmetric market-making strategies using 1000 paths
per gamma value {0.01, 0.1, 0.5} with paper parameters (S0=100, T=1, sigma=2,
dt=0.005, A=140, k=1.5).

### Exp 3: Robustness Study
Tests sensitivity to implementation ambiguities: benchmark definition, fill model,
simultaneous fills, delta flooring, and event ordering.

## Setup

```bash
pip install numpy pandas scipy matplotlib sympy
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
pytest tests/
```

## Key Formulas

**Reservation prices (finite horizon):**
- r_ask = s + ((1-2q)*gamma*sigma^2*(T-t))/2
- r_bid = s + ((-1-2q)*gamma*sigma^2*(T-t))/2
- r = s - q*gamma*sigma^2*(T-t)

**Inventory-aware quote distances (exponential intensity):**
- delta_ask = (1/gamma)*ln(1+gamma/k) + ((1-2q)*gamma*sigma^2*(T-t))/2
- delta_bid = (1/gamma)*ln(1+gamma/k) + ((1+2q)*gamma*sigma^2*(T-t))/2

**Total spread:** delta_ask + delta_bid = gamma*sigma^2*(T-t) + (2/gamma)*ln(1+gamma/k)
