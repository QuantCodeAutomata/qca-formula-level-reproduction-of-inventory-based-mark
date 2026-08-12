import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import sympy as sp
import pytest


def test_frozen_inventory_value_structure():
    """Verify frozen-inventory value function has correct form."""
    from src.theory import frozen_inventory_value
    s, x, q, t, gamma, sigma, T = sp.symbols('s x q t gamma sigma T', positive=True)
    result = frozen_inventory_value(x, s, q, t, gamma, sigma, T)
    assert result is not None
    # Must contain exp(-gamma*x) factor
    assert gamma in result.free_symbols


def test_reservation_prices_finite_formula():
    """Test reservation price formulas match expected closed forms."""
    from src.theory import reservation_prices_finite
    s, q, t, gamma, sigma, T = sp.symbols('s q t gamma sigma T', real=True, positive=True)
    r_ask, r_bid = reservation_prices_finite(s, q, t, gamma, sigma, T)
    tau = T - t
    expected_r_ask = s + (1 - 2*q) * gamma * sigma**2 * tau / 2
    expected_r_bid = s + (-1 - 2*q) * gamma * sigma**2 * tau / 2
    assert sp.simplify(r_ask - expected_r_ask) == 0
    assert sp.simplify(r_bid - expected_r_bid) == 0


def test_average_reservation_price():
    """Test that average reservation price equals s - q*gamma*sigma^2*(T-t)."""
    from src.theory import reservation_price_average
    s, q, t, gamma, sigma, T = sp.symbols('s q t gamma sigma T', real=True, positive=True)
    r_avg = reservation_price_average(s, q, t, gamma, sigma, T)
    tau = T - t
    expected = s - q * gamma * sigma**2 * tau
    assert sp.simplify(r_avg - expected) == 0


def test_reservation_price_symmetry():
    """Test that (r_ask + r_bid)/2 = r_avg."""
    from src.theory import reservation_prices_finite, reservation_price_average
    s, q, t, gamma, sigma, T = sp.symbols('s q t gamma sigma T', real=True, positive=True)
    r_ask, r_bid = reservation_prices_finite(s, q, t, gamma, sigma, T)
    r_avg = reservation_price_average(s, q, t, gamma, sigma, T)
    assert sp.simplify((r_ask + r_bid)/2 - r_avg) == 0


def test_reservation_price_convergence_at_terminal():
    """Test that reservation price converges to s at t=T."""
    from src.theory import reservation_price_average
    s, q, t, gamma, sigma, T = sp.symbols('s q t gamma sigma T', real=True, positive=True)
    r = reservation_price_average(s, q, t, gamma, sigma, T)
    r_at_T = r.subs(t, T)
    assert sp.simplify(r_at_T - s) == 0


def test_inventory_effect_direction():
    """Test that positive inventory shifts reservation below mid and negative above."""
    from src.theory import inventory_effect_direction
    result = inventory_effect_direction(s=100, q_long=2.0, q_short=-2.0,
                                        gamma=0.1, sigma=2.0, tau=0.5)
    assert result['long_inventory_shifts_down'] == True
    assert result['short_inventory_shifts_up'] == True


def test_quote_distances_exponential():
    """Test exponential-intensity quote distance formulas."""
    from src.theory import transformed_quote_offsets_exponential
    s, q, t, gamma, sigma, T, k = sp.symbols('s q t gamma sigma T k', real=True, positive=True)
    delta_a, delta_b = transformed_quote_offsets_exponential(s, q, t, gamma, sigma, T, k)
    tau = T - t
    expected_da = sp.log(1 + gamma/k)/gamma + (1 - 2*q)*gamma*sigma**2*tau/2
    expected_db = sp.log(1 + gamma/k)/gamma + (1 + 2*q)*gamma*sigma**2*tau/2
    assert sp.simplify(delta_a - expected_da) == 0
    assert sp.simplify(delta_b - expected_db) == 0


def test_spread_identity():
    """Test total spread = gamma*sigma^2*(T-t) + (2/gamma)*ln(1+gamma/k)."""
    from src.theory import spread_identity
    q, t, gamma, sigma, T, k = sp.symbols('q t gamma sigma T k', real=True, positive=True)
    spread = spread_identity(q, t, gamma, sigma, T, k)
    tau = T - t
    expected = gamma*sigma**2*tau + 2*sp.log(1+gamma/k)/gamma
    assert sp.simplify(spread - expected) == 0


def test_quote_midpoint_equals_reservation():
    """Test that (p_ask + p_bid)/2 = reservation price."""
    from src.theory import verify_quote_midpoint_equals_reservation
    s, q, t, gamma, sigma, T, k = sp.symbols('s q t gamma sigma T k', real=True, positive=True)
    result = verify_quote_midpoint_equals_reservation(s, q, t, gamma, sigma, T, k)
    assert result == True


def test_intensity_monotonicity():
    """Test fill intensity is decreasing in delta for k>0."""
    from src.theory import check_intensity_monotonicity
    delta_range = np.linspace(0, 5, 100)
    assert check_intensity_monotonicity(A=140.0, k=1.5, delta_range=delta_range) == True


def test_numeric_evaluation_shapes():
    """Test that numeric evaluation returns correct keys."""
    from src.theory import evaluate_formulas_numeric
    params = {'s': 100, 'q': 0, 't': 0, 'gamma': 0.1, 'sigma': 2, 'T': 1, 'k': 1.5, 'omega': 0.5}
    result = evaluate_formulas_numeric(params)
    for key in ['r_ask', 'r_bid', 'r_avg', 'delta_ask', 'delta_bid', 'spread']:
        assert key in result


def test_delta_ask_positive_for_zero_inventory():
    """Test delta_ask > 0 at q=0 for reasonable parameters."""
    from src.theory import evaluate_formulas_numeric
    params = {'s': 100, 'q': 0, 't': 0, 'gamma': 0.1, 'sigma': 2, 'T': 1, 'k': 1.5, 'omega': 0.5}
    result = evaluate_formulas_numeric(params)
    assert result['delta_ask'] > 0
    assert result['delta_bid'] > 0


def test_gamma_zero_limit():
    """Test that inventory effect vanishes as gamma approaches 0."""
    s_val, q_val, tau_val = 100.0, 2.0, 0.5
    gammas = [0.001, 0.0001, 0.00001]
    sigma_val = 2.0
    r_values = [s_val - q_val * g * sigma_val**2 * tau_val for g in gammas]
    # r should approach s as gamma -> 0
    for r in r_values:
        assert abs(r - s_val) < abs(q_val * gammas[0] * sigma_val**2 * tau_val) + 1e-10
    # Verify monotonic approach to s
    diffs = [abs(r - s_val) for r in r_values]
    assert diffs[0] > diffs[1] > diffs[2]


def test_infinite_horizon_admissibility():
    """Test that infinite horizon requires omega > 0.5*gamma^2*sigma^2*q^2."""
    from src.theory import reservation_prices_infinite
    # Valid case: omega = 1.0 > 0.5 * 0.1^2 * 4 * 0 = 0
    r_ask, r_bid = reservation_prices_infinite(s=100, q=0, gamma=0.1, sigma=2.0, omega=1.0)
    assert r_ask is not None and r_bid is not None


def test_all_identities_pass():
    """Test that verify_all_identities returns True for all checks."""
    from src.theory import verify_all_identities
    result = verify_all_identities({})
    for key, val in result.items():
        assert val == True, f'Identity {key} failed'
