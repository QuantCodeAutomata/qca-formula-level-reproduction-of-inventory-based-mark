"""Exp 1 — Formula-Level Reproduction of Inventory-Based Market-Making Theory.

Runner script: verifies all symbolic identities, evaluates formulas numerically,
generates diagnostic plots, and saves a JSON verification report.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Make src/ importable when running from any working directory
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.theory import (
    verify_all_identities,
    evaluate_formulas_numeric,
    check_intensity_monotonicity,
    inventory_effect_direction,
    reservation_prices_infinite,
    s_sym, q_sym, t_sym, T_sym, gamma_sym, sigma_sym, k_sym, omega_sym,
)

RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Default test-parameter set (Avellaneda-Stoikov canonical example)
TEST_PARAMS: dict = {
    's': 100.0, 'q': 0.0, 't': 0.0,
    'gamma': 0.1, 'sigma': 2.0, 'T': 1.0,
    'k': 1.5, 'omega': 0.5,
}


# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    sep = '─' * 60
    print(f'\n{sep}')
    print(f'  {title}')
    print(sep)


# ---------------------------------------------------------------------------
# 1. Symbolic identity verification
# ---------------------------------------------------------------------------

def run_identity_checks() -> dict:
    section('Identity Verification (symbolic)')
    results = verify_all_identities({})
    for name, passed in results.items():
        status = '✓ PASS' if passed else '✗ FAIL'
        print(f'  {status}  {name}')
    return results


# ---------------------------------------------------------------------------
# 2. Numeric formula evaluation
# ---------------------------------------------------------------------------

def run_numeric_evaluation() -> dict:
    section('Numeric Evaluation at Test Parameters')
    print(f'  Parameters: {TEST_PARAMS}')
    numeric = evaluate_formulas_numeric(TEST_PARAMS)
    for name, val in numeric.items():
        print(f'  {name:>12s} = {val:.6f}')
    return numeric


# ---------------------------------------------------------------------------
# 3. Intensity monotonicity
# ---------------------------------------------------------------------------

def run_monotonicity_check() -> bool:
    section('Arrival-Intensity Monotonicity  λ(δ) = A·exp(-k·δ)')
    delta_range = np.linspace(0.0, 10.0, 2000)
    A, k = 1.0, TEST_PARAMS['k']
    result = check_intensity_monotonicity(A, k, delta_range)
    status = '✓ PASS' if result else '✗ FAIL'
    print(f'  A={A}, k={k}  →  strictly decreasing: {status}')
    return result


# ---------------------------------------------------------------------------
# 4. Inventory effect direction
# ---------------------------------------------------------------------------

def run_inventory_direction() -> dict:
    section('Inventory Effect on Reservation Price')
    p = TEST_PARAMS
    tau = p['T'] - p['t']
    result = inventory_effect_direction(
        s=p['s'], q_long=3.0, q_short=-3.0,
        gamma=p['gamma'], sigma=p['sigma'], tau=tau,
    )
    for name, val in result.items():
        status = '✓ PASS' if val else '✗ FAIL'
        print(f'  {status}  {name}')
    return result


# ---------------------------------------------------------------------------
# 5. Plot — Reservation Prices vs Inventory (Finite Horizon)
# ---------------------------------------------------------------------------

def plot_reservation_prices() -> None:
    section('Generating Plot: Reservation Prices vs Inventory')

    p = TEST_PARAMS
    s, gamma, sigma, T = p['s'], p['gamma'], p['sigma'], p['T']

    q_range = np.linspace(-5.0, 5.0, 300)
    t_values = [0.0, 0.25, 0.50, 0.75]
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']   # blue, green, orange, red
    lstyles = {'ask': '-', 'bid': '--', 'avg': ':'}

    fig, ax = plt.subplots(figsize=(11, 6))

    for t_val, color in zip(t_values, colors):
        tau = T - t_val
        r_ask = s + ((1 - 2 * q_range) * gamma * sigma**2 * tau) / 2
        r_bid = s + ((-1 - 2 * q_range) * gamma * sigma**2 * tau) / 2
        r_avg = s - q_range * gamma * sigma**2 * tau

        lbl = f't={t_val}'
        ax.plot(q_range, r_ask, color=color, linestyle=lstyles['ask'],
                linewidth=1.5, label=f'{lbl}  r_ask')
        ax.plot(q_range, r_bid, color=color, linestyle=lstyles['bid'],
                linewidth=1.5, label=f'{lbl}  r_bid')
        ax.plot(q_range, r_avg, color=color, linestyle=lstyles['avg'],
                linewidth=1.5, label=f'{lbl}  r_avg')

    ax.axhline(y=s, color='black', linewidth=0.8, linestyle='-', alpha=0.4,
               label=f'mid-price s={s}')
    ax.set_title('Reservation Prices vs Inventory (Finite Horizon)', fontsize=14)
    ax.set_xlabel('Inventory  q', fontsize=12)
    ax.set_ylabel('Reservation Price', fontsize=12)
    ax.legend(loc='upper right', fontsize=7, ncol=2, framealpha=0.85)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_path = RESULTS_DIR / 'exp1_reservation_prices.png'
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# 6. Plot — Total Spread vs Time to Maturity
# ---------------------------------------------------------------------------

def plot_spread_vs_time() -> None:
    section('Generating Plot: Total Spread vs Time to Maturity')

    k, sigma = TEST_PARAMS['k'], TEST_PARAMS['sigma']
    tau_range = np.linspace(0.0, 1.0, 300)
    gamma_values = [0.01, 0.1, 0.5]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    fig, ax = plt.subplots(figsize=(9, 5))

    for gam, color in zip(gamma_values, colors):
        spread = gam * sigma**2 * tau_range + (2.0 / gam) * np.log(1.0 + gam / k)
        ax.plot(tau_range, spread, color=color, linewidth=2.0,
                label=f'γ = {gam}')

    ax.set_title('Total Spread vs Time to Maturity', fontsize=14)
    ax.set_xlabel('Time to Maturity  τ = T − t', fontsize=12)
    ax.set_ylabel('Total Spread  δ_ask + δ_bid', fontsize=12)
    ax.legend(fontsize=10, framealpha=0.85)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_path = RESULTS_DIR / 'exp1_spread_vs_time.png'
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# 7. Approximation residuals
# ---------------------------------------------------------------------------

def compute_approximation_residuals() -> dict:
    """Compute numeric approximation residuals to quantify formula accuracy."""
    p = TEST_PARAMS
    gam, sig, k = p['gamma'], p['sigma'], p['k']
    tau = p['T'] - p['t']
    s, q, omega = p['s'], p['q'], p['omega']

    # Residual 1: first-order Taylor of the ln spread term
    #   exact:  (2/γ)·ln(1 + γ/k)
    #   approx: 2/k   [from ln(1+x) ≈ x as γ→0]
    exact_ln_term = (2.0 / gam) * np.log(1.0 + gam / k)
    approx_ln_term = 2.0 / k
    spread_first_order_residual = float(abs(exact_ln_term - approx_ln_term))

    # Residual 2: reservation price r_avg at maturity (must vanish)
    #   r_avg(t=T) = s - q·γ·σ²·0 = s  →  residual = 0
    r_at_T = s - q * gam * sig**2 * 0.0
    r_avg_at_T_residual = float(abs(r_at_T - s))

    # Residual 3: finite-horizon vs. infinite-horizon r_ask at test point
    #   finite:   r_ask = s + (1-2q)·γ·σ²·τ / 2
    r_ask_finite = s + ((1.0 - 2.0 * q) * gam * sig**2 * tau) / 2.0
    #   infinite: r_ask_inf = s + (1/γ)·ln(1 + (1-2q)·γ²·σ² / (2ω - γ²·q²·σ²))
    denom = 2.0 * omega - gam**2 * q**2 * sig**2
    r_ask_inf = s + (1.0 / gam) * np.log(1.0 + ((1.0 - 2.0 * q) * gam**2 * sig**2) / denom)
    finite_infinite_r_ask_residual = float(abs(r_ask_finite - r_ask_inf))

    return {
        'spread_first_order_residual': spread_first_order_residual,
        'r_avg_at_T_residual': r_avg_at_T_residual,
        'finite_infinite_r_ask_residual': finite_infinite_r_ask_residual,
        'description': {
            'spread_first_order_residual': (
                '|(2/γ)·ln(1+γ/k) - 2/k| — error from linearising the ln spread term'
            ),
            'r_avg_at_T_residual': (
                '|r_avg(t=T) - s| — should be exactly 0 (convergence at maturity)'
            ),
            'finite_infinite_r_ask_residual': (
                '|r_ask_finite - r_ask_inf| — finite vs. infinite horizon comparison'
            ),
        },
    }


# ---------------------------------------------------------------------------
# 8. Save verification report
# ---------------------------------------------------------------------------

def save_verification_report(
    identity_checks: dict,
    numeric_eval: dict,
    residuals: dict,
) -> None:
    section('Saving Verification Report')

    report = {
        'experiment': 'Exp 1 — Formula-Level Reproduction of Inventory-Based Market-Making Theory',
        'test_parameters': TEST_PARAMS,
        'identity_checks': identity_checks,
        'numeric_evaluation': numeric_eval,
        'approximation_residuals': residuals,
    }

    out_path = RESULTS_DIR / 'exp1_verification_report.json'
    with open(str(out_path), 'w') as fh:
        json.dump(report, fh, indent=2)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print('\n' + '═' * 60)
    print('  Exp 1 — Avellaneda-Stoikov Market-Making Theory')
    print('═' * 60)

    identity_checks = run_identity_checks()
    numeric_eval    = run_numeric_evaluation()
    _mono           = run_monotonicity_check()
    _inv_dir        = run_inventory_direction()
    plot_reservation_prices()
    plot_spread_vs_time()
    residuals       = compute_approximation_residuals()

    section('Approximation Residuals')
    for key, val in residuals.items():
        if key != 'description':
            print(f'  {key}: {val:.6e}')

    save_verification_report(identity_checks, numeric_eval, residuals)

    section('Done')
    all_ok = all(identity_checks.values())
    status = '✓ All identities verified' if all_ok else '✗ Some identities FAILED'
    print(f'  {status}')


if __name__ == '__main__':
    main()
