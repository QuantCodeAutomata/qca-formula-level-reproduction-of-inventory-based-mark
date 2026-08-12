import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, Callable
from dataclasses import dataclass

from src.strategies import (
    reservation_price, inventory_aware_quotes,
    symmetric_quotes_dynamic, symmetric_quotes_constant,
    fill_intensity, total_spread,
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticCounters:
    lambda_dt_gt_1_count: int = 0       # steps where lambda*dt > 1
    simultaneous_fill_count: int = 0    # steps with both bid and ask fill
    negative_delta_ask_count: int = 0   # steps where delta_ask < 0
    negative_delta_bid_count: int = 0   # steps where delta_bid < 0
    total_steps: int = 0
    total_paths: int = 0


@dataclass
class SimulationResult:
    terminal_profits: np.ndarray        # shape (n_sims,)
    terminal_inventories: np.ndarray    # shape (n_sims,)
    diagnostics: DiagnosticCounters
    strategy_name: str
    gamma: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_quotes(
    strategy: str, S: float, q: float, gamma: float, sigma: float, tau: float, k: float
) -> Tuple[float, float, float, float]:
    """Dispatch to the correct quoting function."""
    if strategy == 'inventory_aware':
        return inventory_aware_quotes(S, q, gamma, sigma, tau, k)
    if strategy == 'symmetric_dynamic':
        return symmetric_quotes_dynamic(S, q, gamma, sigma, tau, k)
    if strategy == 'symmetric_constant':
        return symmetric_quotes_constant(S, q, gamma, k)
    raise ValueError(f"Unknown strategy: {strategy!r}")


def _draw_eps(rng: np.random.Generator) -> float:
    """Draw epsilon in {-1, +1} with equal probability."""
    return 2.0 * float(rng.integers(0, 2)) - 1.0


# ---------------------------------------------------------------------------
# Single-path simulation
# ---------------------------------------------------------------------------

def simulate_single_path(
    strategy: str,
    gamma: float,
    config,
    rng: np.random.Generator,
    fill_model: str = 'bernoulli',
    allow_simultaneous_fills: bool = True,
    floor_negative_deltas: bool = False,
    event_order: str = 'fills_then_price',
    # Optional pre-generated arrays for common random numbers (CRN).
    # Each has shape (n_steps,).
    price_shocks: Optional[np.ndarray] = None,       # values in {-1.0, +1.0}
    fill_uniforms_ask: Optional[np.ndarray] = None,  # uniform [0, 1)
    fill_uniforms_bid: Optional[np.ndarray] = None,  # uniform [0, 1)
    fill_counts_ask: Optional[np.ndarray] = None,    # integer Poisson counts
    fill_counts_bid: Optional[np.ndarray] = None,    # integer Poisson counts
) -> Tuple[float, float, dict]:
    """Simulate ONE path; return (terminal_profit, terminal_inventory, diagnostics_dict)."""
    S = config.S0
    q = float(config.q0)
    X = config.X0
    T = config.T
    dt = config.dt
    sigma = config.sigma
    A = config.A
    k = config.k
    n_steps = config.n_steps

    diag = {
        'lambda_dt_gt_1_count': 0,
        'simultaneous_fill_count': 0,
        'negative_delta_ask_count': 0,
        'negative_delta_bid_count': 0,
        'total_steps': n_steps,
        'total_paths': 1,
    }

    sqrt_dt = np.sqrt(dt)

    for i in range(n_steps):
        tau = T - i * dt

        # ---- (1) Price update first if requested ----
        if event_order == 'price_then_fills':
            eps = price_shocks[i] if price_shocks is not None else _draw_eps(rng)
            S = S + eps * sigma * sqrt_dt

        # ---- (2) Compute quotes ----
        delta_ask, delta_bid, p_ask_price, p_bid_price = _get_quotes(
            strategy, S, q, gamma, sigma, tau, k
        )

        # ---- (3) Diagnostic: negative deltas ----
        if delta_ask < 0:
            diag['negative_delta_ask_count'] += 1
        if delta_bid < 0:
            diag['negative_delta_bid_count'] += 1

        # ---- (4) Optionally floor negative deltas ----
        if floor_negative_deltas:
            if delta_ask < 0:
                delta_ask = 0.0
                p_ask_price = S + delta_ask
            if delta_bid < 0:
                delta_bid = 0.0
                p_bid_price = S - delta_bid

        # ---- (5) Intensities and fill probabilities ----
        lam_ask = fill_intensity(delta_ask, A, k)
        lam_bid = fill_intensity(delta_bid, A, k)
        p_a = lam_ask * dt
        p_b = lam_bid * dt

        # ---- (6) Diagnostic: lambda*dt > 1 ----
        if p_a > 1.0 or p_b > 1.0:
            diag['lambda_dt_gt_1_count'] += 1

        # ---- (7) Fill decisions ----
        if fill_model == 'bernoulli':
            u_a = fill_uniforms_ask[i] if fill_uniforms_ask is not None else rng.random()
            u_b = fill_uniforms_bid[i] if fill_uniforms_bid is not None else rng.random()
            ask_fill = bool(u_a < p_a)
            bid_fill = bool(u_b < p_b)
        elif fill_model == 'bernoulli_clipped':
            u_a = fill_uniforms_ask[i] if fill_uniforms_ask is not None else rng.random()
            u_b = fill_uniforms_bid[i] if fill_uniforms_bid is not None else rng.random()
            ask_fill = bool(u_a < min(p_a, 1.0))
            bid_fill = bool(u_b < min(p_b, 1.0))
        elif fill_model == 'poisson':
            if fill_counts_ask is not None:
                n_a = int(fill_counts_ask[i])
                n_b = int(fill_counts_bid[i])
            else:
                n_a = rng.poisson(lam_ask * dt)
                n_b = rng.poisson(lam_bid * dt)
            ask_fill = n_a > 0
            bid_fill = n_b > 0
        else:
            raise ValueError(f"Unknown fill_model: {fill_model!r}")

        # ---- (8) Simultaneous-fill diagnostic and optional resolution ----
        if ask_fill and bid_fill:
            diag['simultaneous_fill_count'] += 1
            if not allow_simultaneous_fills:
                # Keep only the higher-probability side
                if p_a >= p_b:
                    bid_fill = False
                else:
                    ask_fill = False

        # ---- (9) Update inventory and cash ----
        if ask_fill:
            q -= 1.0
            X += p_ask_price
        if bid_fill:
            q += 1.0
            X -= p_bid_price

        # ---- (10) Price update last if requested ----
        if event_order == 'fills_then_price':
            eps = price_shocks[i] if price_shocks is not None else _draw_eps(rng)
            S = S + eps * sigma * sqrt_dt

    return X + q * S, q, diag


# ---------------------------------------------------------------------------
# Monte Carlo runners
# ---------------------------------------------------------------------------

def run_monte_carlo(
    strategy: str,
    gamma: float,
    config,
    seed: int = 42,
    fill_model: str = 'bernoulli',
    allow_simultaneous_fills: bool = True,
    floor_negative_deltas: bool = False,
    event_order: str = 'fills_then_price',
) -> SimulationResult:
    """Run n_sims independent paths and return a SimulationResult."""
    rng = np.random.default_rng(seed)
    n_sims = config.n_sims

    terminal_profits = np.zeros(n_sims)
    terminal_inventories = np.zeros(n_sims)
    total_diag = DiagnosticCounters(total_paths=n_sims, total_steps=n_sims * config.n_steps)

    for i in range(n_sims):
        profit, inv, d = simulate_single_path(
            strategy, gamma, config, rng,
            fill_model=fill_model,
            allow_simultaneous_fills=allow_simultaneous_fills,
            floor_negative_deltas=floor_negative_deltas,
            event_order=event_order,
        )
        terminal_profits[i] = profit
        terminal_inventories[i] = inv
        total_diag.lambda_dt_gt_1_count += d['lambda_dt_gt_1_count']
        total_diag.simultaneous_fill_count += d['simultaneous_fill_count']
        total_diag.negative_delta_ask_count += d['negative_delta_ask_count']
        total_diag.negative_delta_bid_count += d['negative_delta_bid_count']

    return SimulationResult(terminal_profits, terminal_inventories, total_diag, strategy, gamma)


def run_monte_carlo_paired(
    gamma: float,
    config,
    seed: int = 42,
    strategy_inv: str = 'inventory_aware',
    strategy_sym: str = 'symmetric_dynamic',
    fill_model: str = 'bernoulli',
    allow_simultaneous_fills: bool = True,
    floor_negative_deltas: bool = False,
    event_order: str = 'fills_then_price',
) -> Tuple[SimulationResult, SimulationResult]:
    """
    Run two strategies with common random numbers (CRN) for variance reduction.

    All price shocks and fill uniforms are generated upfront and shared
    between the two strategies so that differences in results are attributable
    to the strategy, not to noise.
    """
    rng = np.random.default_rng(seed)
    n_sims = config.n_sims
    n_steps = config.n_steps

    # --- Pre-generate all random arrays (CRN) ---
    # Price shocks: uniform draw mapped to {-1, +1}
    price_shocks_all = np.where(
        rng.random(size=(n_sims, n_steps)) < 0.5, -1.0, 1.0
    )
    # Fill uniforms for Bernoulli models
    fill_u_ask = rng.random(size=(n_sims, n_steps))
    fill_u_bid = rng.random(size=(n_sims, n_steps))
    # Poisson counts using nominal rate A*dt (CRN approximation)
    nominal_rate = config.A * config.dt
    fill_c_ask = rng.poisson(nominal_rate, size=(n_sims, n_steps))
    fill_c_bid = rng.poisson(nominal_rate, size=(n_sims, n_steps))

    profits_inv = np.zeros(n_sims)
    invs_inv = np.zeros(n_sims)
    profits_sym = np.zeros(n_sims)
    invs_sym = np.zeros(n_sims)

    diag_inv = DiagnosticCounters(total_paths=n_sims, total_steps=n_sims * n_steps)
    diag_sym = DiagnosticCounters(total_paths=n_sims, total_steps=n_sims * n_steps)

    for i in range(n_sims):
        kwargs = dict(
            fill_model=fill_model,
            allow_simultaneous_fills=allow_simultaneous_fills,
            floor_negative_deltas=floor_negative_deltas,
            event_order=event_order,
            price_shocks=price_shocks_all[i],
            fill_uniforms_ask=fill_u_ask[i],
            fill_uniforms_bid=fill_u_bid[i],
            fill_counts_ask=fill_c_ask[i],
            fill_counts_bid=fill_c_bid[i],
        )

        p_inv, q_inv, d_inv = simulate_single_path(strategy_inv, gamma, config, rng, **kwargs)
        p_sym, q_sym, d_sym = simulate_single_path(strategy_sym, gamma, config, rng, **kwargs)

        profits_inv[i] = p_inv
        invs_inv[i] = q_inv
        profits_sym[i] = p_sym
        invs_sym[i] = q_sym

        for attr in ('lambda_dt_gt_1_count', 'simultaneous_fill_count',
                     'negative_delta_ask_count', 'negative_delta_bid_count'):
            setattr(diag_inv, attr, getattr(diag_inv, attr) + d_inv[attr])
            setattr(diag_sym, attr, getattr(diag_sym, attr) + d_sym[attr])

    result_inv = SimulationResult(profits_inv, invs_inv, diag_inv, strategy_inv, gamma)
    result_sym = SimulationResult(profits_sym, invs_sym, diag_sym, strategy_sym, gamma)
    return result_inv, result_sym


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def compute_summary_stats(result: SimulationResult) -> dict:
    """Compute mean and std of terminal profit and inventory."""
    return {
        'mean_profit': float(np.mean(result.terminal_profits)),
        'std_profit': float(np.std(result.terminal_profits, ddof=1)),
        'mean_inventory': float(np.mean(result.terminal_inventories)),
        'std_inventory': float(np.std(result.terminal_inventories, ddof=1)),
        'strategy_name': result.strategy_name,
        'gamma': result.gamma,
    }


# ---------------------------------------------------------------------------
# Illustrative single path (full time series)
# ---------------------------------------------------------------------------

def run_illustrative_path(
    gamma: float,
    config,
    seed: int = 123,
) -> dict:
    """
    Simulate ONE inventory_aware path and return full time-series arrays.

    Keys: 'time', 'S', 'r', 'p_ask', 'p_bid', 'q', 'X', 'profit'.
    Each array has length n_steps + 1 (one entry per grid point).
    """
    rng = np.random.default_rng(seed)
    S = config.S0
    q = float(config.q0)
    X = config.X0
    T = config.T
    dt = config.dt
    sigma = config.sigma
    A = config.A
    k = config.k
    n_steps = config.n_steps
    n_points = n_steps + 1
    sqrt_dt = np.sqrt(dt)

    time_arr = config.time_grid
    S_arr = np.zeros(n_points)
    r_arr = np.zeros(n_points)
    p_ask_arr = np.zeros(n_points)
    p_bid_arr = np.zeros(n_points)
    q_arr = np.zeros(n_points)
    X_arr = np.zeros(n_points)
    profit_arr = np.zeros(n_points)

    # --- Record initial state at t = 0 ---
    tau0 = T
    _, _, p_a0, p_b0 = inventory_aware_quotes(S, q, gamma, sigma, tau0, k)
    S_arr[0] = S
    r_arr[0] = reservation_price(S, q, gamma, sigma, tau0)
    p_ask_arr[0] = p_a0
    p_bid_arr[0] = p_b0
    q_arr[0] = q
    X_arr[0] = X
    profit_arr[0] = X + q * S

    for i in range(n_steps):
        tau = T - i * dt

        # Compute quotes with current state
        delta_ask, delta_bid, p_ask_price, p_bid_price = inventory_aware_quotes(
            S, q, gamma, sigma, tau, k
        )

        # Fill decisions (bernoulli, no clipping — paper-faithful)
        lam_ask = fill_intensity(delta_ask, A, k)
        lam_bid = fill_intensity(delta_bid, A, k)
        ask_fill = rng.random() < lam_ask * dt
        bid_fill = rng.random() < lam_bid * dt

        # Update inventory and cash (fills before price, i.e. default order)
        if ask_fill:
            q -= 1.0
            X += p_ask_price
        if bid_fill:
            q += 1.0
            X -= p_bid_price

        # Update mid-price
        eps = 2.0 * float(rng.integers(0, 2)) - 1.0
        S = S + eps * sigma * sqrt_dt

        # Record state at t = (i+1)*dt
        tau_next = T - (i + 1) * dt
        _, _, p_a_next, p_b_next = inventory_aware_quotes(S, q, gamma, sigma, tau_next, k)
        S_arr[i + 1] = S
        r_arr[i + 1] = reservation_price(S, q, gamma, sigma, tau_next)
        p_ask_arr[i + 1] = p_a_next
        p_bid_arr[i + 1] = p_b_next
        q_arr[i + 1] = q
        X_arr[i + 1] = X
        profit_arr[i + 1] = X + q * S

    return {
        'time': time_arr,
        'S': S_arr,
        'r': r_arr,
        'p_ask': p_ask_arr,
        'p_bid': p_bid_arr,
        'q': q_arr,
        'X': X_arr,
        'profit': profit_arr,
    }
