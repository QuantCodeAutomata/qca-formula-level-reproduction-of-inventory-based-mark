import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from src.config import SimConfig
from src.strategies import (
    reservation_price, inventory_aware_quotes, symmetric_quotes_dynamic,
    symmetric_quotes_constant, fill_intensity, total_spread
)


def test_config_n_steps():
    config = SimConfig()
    assert config.n_steps == 200


def test_config_time_grid_length():
    config = SimConfig()
    grid = config.time_grid
    assert len(grid) == 201
    assert abs(grid[0] - 0.0) < 1e-10
    assert abs(grid[-1] - 1.0) < 1e-10


def test_reservation_price_formula():
    """Test r = S - q*gamma*sigma^2*tau."""
    r = reservation_price(S=100.0, q=2.0, gamma=0.1, sigma=2.0, tau=0.5)
    expected = 100.0 - 2.0 * 0.1 * 4.0 * 0.5
    assert abs(r - expected) < 1e-10


def test_reservation_price_zero_inventory():
    """Reservation price equals mid-price when q=0."""
    r = reservation_price(S=100.0, q=0, gamma=0.1, sigma=2.0, tau=0.5)
    assert abs(r - 100.0) < 1e-10


def test_reservation_price_at_terminal():
    """Reservation price approaches S when tau=0."""
    r = reservation_price(S=100.0, q=5.0, gamma=0.5, sigma=2.0, tau=0.0)
    assert abs(r - 100.0) < 1e-10


def test_inventory_aware_quotes_midpoint():
    """Quote midpoint (p_ask+p_bid)/2 should equal reservation price."""
    S, q, gamma, sigma, tau, k = 100.0, 1.0, 0.1, 2.0, 0.5, 1.5
    delta_a, delta_b, p_ask, p_bid = inventory_aware_quotes(S, q, gamma, sigma, tau, k)
    r = reservation_price(S, q, gamma, sigma, tau)
    midpoint = (p_ask + p_bid) / 2
    assert abs(midpoint - r) < 1e-10


def test_inventory_aware_spread_identity():
    """Total spread should match the identity formula."""
    S, q, gamma, sigma, tau, k = 100.0, 0.0, 0.1, 2.0, 0.5, 1.5
    delta_a, delta_b, p_ask, p_bid = inventory_aware_quotes(S, q, gamma, sigma, tau, k)
    total = delta_a + delta_b
    expected = gamma * sigma**2 * tau + (2/gamma) * np.log(1 + gamma/k)
    assert abs(total - expected) < 1e-10


def test_total_spread_formula():
    """Test spread identity function."""
    gamma, sigma, tau, k = 0.1, 2.0, 0.5, 1.5
    spread = total_spread(gamma, sigma, tau, k)
    expected = gamma * sigma**2 * tau + (2/gamma) * np.log(1 + gamma/k)
    assert abs(spread - expected) < 1e-10


def test_symmetric_dynamic_spread():
    """Symmetric dynamic benchmark uses same total spread as inventory-aware."""
    S, q, gamma, sigma, tau, k = 100.0, 3.0, 0.1, 2.0, 0.5, 1.5
    da, db, pa, pb = inventory_aware_quotes(S, q, gamma, sigma, tau, k)
    da_sym, db_sym, pa_sym, pb_sym = symmetric_quotes_dynamic(S, q, gamma, sigma, tau, k)
    assert abs((da + db) - (da_sym + db_sym)) < 1e-10
    # Symmetric is centered at mid-price
    assert abs((pa_sym + pb_sym)/2 - S) < 1e-10


def test_fill_intensity_positive():
    """Fill intensity is positive."""
    lam = fill_intensity(delta=0.5, A=140.0, k=1.5)
    assert lam > 0


def test_fill_intensity_monotone():
    """Fill intensity is decreasing in delta."""
    deltas = [0.1, 0.5, 1.0, 2.0]
    lams = [fill_intensity(d, A=140.0, k=1.5) for d in deltas]
    for i in range(len(lams)-1):
        assert lams[i] > lams[i+1]


def test_fill_intensity_at_zero():
    """At delta=0, intensity equals A."""
    lam = fill_intensity(delta=0.0, A=140.0, k=1.5)
    assert abs(lam - 140.0) < 1e-10


def test_monte_carlo_returns_correct_size():
    """run_monte_carlo returns arrays of correct size."""
    from src.simulator import run_monte_carlo
    config = SimConfig(n_sims=50)  # small for speed
    result = run_monte_carlo('inventory_aware', gamma=0.1, config=config, seed=42)
    assert len(result.terminal_profits) == 50
    assert len(result.terminal_inventories) == 50


def test_monte_carlo_finite_results():
    """All terminal profits and inventories should be finite."""
    from src.simulator import run_monte_carlo
    config = SimConfig(n_sims=50)
    result = run_monte_carlo('inventory_aware', gamma=0.1, config=config, seed=42)
    assert np.all(np.isfinite(result.terminal_profits))
    assert np.all(np.isfinite(result.terminal_inventories))


def test_inventory_aware_lower_variance():
    """Inventory-aware strategy should have lower profit variance than symmetric."""
    from src.simulator import run_monte_carlo_paired, compute_summary_stats
    config = SimConfig(n_sims=200)  # small for speed
    inv_result, sym_result = run_monte_carlo_paired(gamma=0.5, config=config, seed=42)
    inv_stats = compute_summary_stats(inv_result)
    sym_stats = compute_summary_stats(sym_result)
    # For gamma=0.5, the effect should be clear
    assert inv_stats['std_profit'] < sym_stats['std_profit'], \
        f"Expected inv std_profit < sym std_profit but got {inv_stats['std_profit']:.2f} vs {sym_stats['std_profit']:.2f}"


def test_inventory_aware_lower_inventory_variance():
    """Inventory-aware strategy should have lower terminal inventory variance."""
    from src.simulator import run_monte_carlo_paired, compute_summary_stats
    config = SimConfig(n_sims=200)
    inv_result, sym_result = run_monte_carlo_paired(gamma=0.5, config=config, seed=42)
    inv_stats = compute_summary_stats(inv_result)
    sym_stats = compute_summary_stats(sym_result)
    assert inv_stats['std_inventory'] < sym_stats['std_inventory'], \
        f"Expected inv std_inv < sym std_inv but got {inv_stats['std_inventory']:.2f} vs {sym_stats['std_inventory']:.2f}"


def test_illustrative_path_keys():
    """Illustrative path should return all required keys."""
    from src.simulator import run_illustrative_path
    config = SimConfig()
    path = run_illustrative_path(gamma=0.1, config=config, seed=123)
    for key in ['time', 'S', 'r', 'p_ask', 'p_bid', 'q', 'X', 'profit']:
        assert key in path, f'Missing key: {key}'


def test_illustrative_path_lengths():
    """All path arrays should have the same length."""
    from src.simulator import run_illustrative_path
    config = SimConfig()
    path = run_illustrative_path(gamma=0.1, config=config, seed=123)
    n = len(path['time'])
    for key in ['S', 'r', 'p_ask', 'p_bid', 'q', 'profit']:
        assert len(path[key]) == n, f'Length mismatch for {key}'


def test_reservation_price_moves_opposite_to_inventory():
    """When inventory increases, reservation price should decrease."""
    r_high_q = reservation_price(S=100.0, q=3.0, gamma=0.1, sigma=2.0, tau=0.5)
    r_low_q = reservation_price(S=100.0, q=1.0, gamma=0.1, sigma=2.0, tau=0.5)
    r_zero_q = reservation_price(S=100.0, q=0.0, gamma=0.1, sigma=2.0, tau=0.5)
    assert r_high_q < r_low_q < r_zero_q
