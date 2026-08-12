# Using sympy — Context7 confirmed

import numpy as np
import sympy as sp
from sympy import symbols, exp, log, sqrt, simplify, Symbol, Rational
from typing import Dict, Tuple, Any

# ---------------------------------------------------------------------------
# Module-level symbolic variables
# ---------------------------------------------------------------------------
s_sym, t_sym, T_sym = sp.symbols('s t T', real=True, positive=True)
q_sym = sp.symbols('q', real=True)
gamma_sym, sigma_sym, k_sym, omega_sym = sp.symbols('gamma sigma k omega', real=True, positive=True)
x_sym = sp.symbols('x', real=True)
tau_sym = T_sym - t_sym  # time remaining


# ---------------------------------------------------------------------------
# 1. Frozen-inventory value function
# ---------------------------------------------------------------------------

def frozen_inventory_value(x, s, q, t, gamma, sigma, T) -> sp.Expr:
    """Return the closed-form value function for frozen-inventory exponential utility.

    v(x, s, q, t) = -exp(-γ·x) · exp(-γ·q·s) · exp(γ²·q²·σ²·(T-t) / 2)

    This solution is obtained by solving the HJB equation under the
    assumption that the inventory q is *frozen* (does not evolve), giving
    an exact closed form for the exponential utility maximisation problem.

    Parameters
    ----------
    x : sympy expression or float
        Current cash holding.
    s : sympy expression or float
        Mid-price of the risky asset.
    q : sympy expression or float
        Inventory (number of shares held).
    t : sympy expression or float
        Current time.
    gamma : sympy expression or float
        Absolute risk-aversion coefficient (γ > 0).
    sigma : sympy expression or float
        Volatility of the mid-price (σ > 0).
    T : sympy expression or float
        Terminal time horizon (T > t).

    Returns
    -------
    sympy.Expr
        Symbolic expression for v(x, s, q, t).
    """
    tau = T - t
    return -exp(-gamma * x) * exp(-gamma * q * s) * exp((gamma**2 * q**2 * sigma**2 * tau) / 2)


# ---------------------------------------------------------------------------
# 2. Finite-horizon reservation prices
# ---------------------------------------------------------------------------

def reservation_prices_finite(s, q, t, gamma, sigma, T) -> Tuple[sp.Expr, sp.Expr]:
    """Return the finite-horizon reservation ask and bid prices.

    Derived by indifference conditions on the frozen-inventory value function:

    - Bid (buyer) indifference: v(x - r_b, s, q+1, t) = v(x, s, q, t)
      Expanding and cancelling exp(-γ·x):
          exp(γ·r_b) · exp(-γ·s) · exp(γ²·(2q+1)·σ²·τ / 2) = 1
      → r_b = s - γ·(2q+1)·σ²·τ / 2
            = s + (-1-2q)·γ·σ²·τ / 2

    - Ask (seller) indifference: v(x + r_a, s, q-1, t) = v(x, s, q, t)
      Expanding and cancelling exp(-γ·x):
          exp(-γ·r_a) · exp(γ·s) · exp(γ²·(1-2q)·σ²·τ / 2) = 1
      → r_a = s + (1-2q)·γ·σ²·τ / 2

    Parameters
    ----------
    s : sympy expression or float
        Mid-price.
    q : sympy expression or float
        Current inventory.
    t : sympy expression or float
        Current time.
    gamma : sympy expression or float
        Absolute risk-aversion coefficient.
    sigma : sympy expression or float
        Mid-price volatility.
    T : sympy expression or float
        Terminal time.

    Returns
    -------
    tuple[sympy.Expr, sympy.Expr]
        (r_ask, r_bid) — reservation ask and bid prices.
    """
    tau = T - t
    r_ask = s + ((1 - 2 * q) * gamma * sigma**2 * tau) / 2
    r_bid = s + ((-1 - 2 * q) * gamma * sigma**2 * tau) / 2
    return r_ask, r_bid


# ---------------------------------------------------------------------------
# 3. Average reservation price
# ---------------------------------------------------------------------------

def reservation_price_average(s, q, t, gamma, sigma, T) -> sp.Expr:
    """Return the mid-point of the finite-horizon reservation ask and bid prices.

    r = (r_ask + r_bid) / 2 = s - q·γ·σ²·(T-t)

    This is the market-maker's *indifference price*: the mid-quote is set at
    s adjusted downward (for long inventory) or upward (for short inventory)
    to incentivise inventory mean-reversion.

    Parameters
    ----------
    s : sympy expression or float
        Mid-price.
    q : sympy expression or float
        Current inventory.
    t : sympy expression or float
        Current time.
    gamma : sympy expression or float
        Absolute risk-aversion coefficient.
    sigma : sympy expression or float
        Mid-price volatility.
    T : sympy expression or float
        Terminal time.

    Returns
    -------
    sympy.Expr
        Average reservation price r(s, q, t).
    """
    tau = T - t
    return s - q * gamma * sigma**2 * tau


# ---------------------------------------------------------------------------
# 4. Infinite-horizon reservation prices
# ---------------------------------------------------------------------------

def reservation_prices_infinite(s, q, gamma, sigma, omega) -> Tuple[sp.Expr, sp.Expr]:
    """Return infinite-horizon reservation ask and bid prices.

    In the infinite-horizon (stationary) formulation the time-remaining τ is
    replaced by a constant ω (related to the ergodic return).  The prices are:

        r_ask_∞ = s + (1/γ)·ln(1 + (1-2q)·γ²·σ² / (2ω - γ²·q²·σ²))
        r_bid_∞ = s + (1/γ)·ln(1 + (-1-2q)·γ²·σ² / (2ω - γ²·q²·σ²))

    Admissibility condition: ω > (1/2)·γ²·σ²·q² (so denominator > 0).

    Parameters
    ----------
    s : sympy expression or float
        Mid-price.
    q : sympy expression or float
        Current inventory.
    gamma : sympy expression or float
        Absolute risk-aversion coefficient.
    sigma : sympy expression or float
        Mid-price volatility.
    omega : sympy expression or float
        Ergodic-return / exponential-decay coefficient (ω > 0).

    Returns
    -------
    tuple[sympy.Expr, sympy.Expr]
        (r_ask_inf, r_bid_inf) — infinite-horizon reservation prices.
    """
    denom = 2 * omega - gamma**2 * q**2 * sigma**2
    r_ask_inf = s + (1 / gamma) * log(1 + ((1 - 2 * q) * gamma**2 * sigma**2) / denom)
    r_bid_inf = s + (1 / gamma) * log(1 + ((-1 - 2 * q) * gamma**2 * sigma**2) / denom)
    return r_ask_inf, r_bid_inf


# ---------------------------------------------------------------------------
# 5. Optimal quote offsets under exponential intensity
# ---------------------------------------------------------------------------

def transformed_quote_offsets_exponential(
    s, q, t, gamma, sigma, T, k
) -> Tuple[sp.Expr, sp.Expr]:
    """Return optimal half-spreads for exponential order-arrival intensity λ(δ) = A·exp(-k·δ).

    Solving the HJB for the full problem (with Poisson order arrivals at
    intensity λ(δ) = A·exp(-k·δ)) gives the optimal offsets from the mid-price:

        δ_ask = (r_ask - s) + (1/γ)·ln(1 + γ/k)
              = (1/γ)·ln(1 + γ/k) + (1-2q)·γ·σ²·τ / 2

        δ_bid = (s - r_bid) + (1/γ)·ln(1 + γ/k)
              = (1/γ)·ln(1 + γ/k) + (1+2q)·γ·σ²·τ / 2

    where τ = T - t and r_ask, r_bid are the finite-horizon reservation prices.

    Parameters
    ----------
    s : sympy expression or float
        Mid-price (unused in the offset formulas but retained for clarity).
    q : sympy expression or float
        Current inventory.
    t : sympy expression or float
        Current time.
    gamma : sympy expression or float
        Absolute risk-aversion coefficient.
    sigma : sympy expression or float
        Mid-price volatility.
    T : sympy expression or float
        Terminal time.
    k : sympy expression or float
        Exponential decay coefficient of the arrival-intensity function (k > 0).

    Returns
    -------
    tuple[sympy.Expr, sympy.Expr]
        (delta_ask, delta_bid) — optimal ask and bid offsets from s.
    """
    tau = T - t
    log_term = (1 / gamma) * log(1 + gamma / k)
    delta_ask = log_term + ((1 - 2 * q) * gamma * sigma**2 * tau) / 2
    delta_bid = log_term + ((1 + 2 * q) * gamma * sigma**2 * tau) / 2
    return delta_ask, delta_bid


# ---------------------------------------------------------------------------
# 6. Total spread identity
# ---------------------------------------------------------------------------

def spread_identity(q, t, gamma, sigma, T, k) -> sp.Expr:
    """Return the total quoted spread as a sympy expression.

    The total spread is inventory-independent:

        spread = δ_ask + δ_bid = γ·σ²·(T-t) + (2/γ)·ln(1 + γ/k)

    This is a key property: the *width* of the market-maker's quote is
    determined solely by risk aversion, volatility, time horizon, and the
    shape of the arrival-intensity function — not by current inventory q.

    Parameters
    ----------
    q : sympy expression or float
        Current inventory (present for interface consistency; not used).
    t : sympy expression or float
        Current time.
    gamma : sympy expression or float
        Absolute risk-aversion coefficient.
    sigma : sympy expression or float
        Mid-price volatility.
    T : sympy expression or float
        Terminal time.
    k : sympy expression or float
        Exponential decay coefficient of the arrival-intensity function.

    Returns
    -------
    sympy.Expr
        Total spread γ·σ²·τ + (2/γ)·ln(1 + γ/k).
    """
    tau = T - t
    return gamma * sigma**2 * tau + (2 / gamma) * log(1 + gamma / k)


# ---------------------------------------------------------------------------
# 7. Verify quote midpoint equals reservation price
# ---------------------------------------------------------------------------

def verify_quote_midpoint_equals_reservation(s, q, t, gamma, sigma, T, k) -> bool:
    """Verify symbolically that the posted-quote midpoint equals the reservation price.

    The posted quotes are:
        p_ask = s + δ_ask,   p_bid = s - δ_bid

    The midpoint (p_ask + p_bid) / 2 must equal the average reservation price r:
        (p_ask + p_bid) / 2
          = s + (δ_ask - δ_bid) / 2
          = s + [-(4q·γ·σ²·τ/2)] / 2
          = s - q·γ·σ²·τ  = r  ✓

    Parameters
    ----------
    s, q, t, gamma, sigma, T, k : sympy expressions
        Symbolic variables for price, inventory, time, risk-aversion, volatility,
        horizon, and intensity-decay respectively.

    Returns
    -------
    bool
        True if simplify((p_ask + p_bid)/2 - r) == 0, False otherwise.
    """
    delta_ask, delta_bid = transformed_quote_offsets_exponential(s, q, t, gamma, sigma, T, k)
    r = reservation_price_average(s, q, t, gamma, sigma, T)
    p_ask = s + delta_ask
    p_bid = s - delta_bid
    diff = simplify((p_ask + p_bid) / 2 - r)
    return diff == 0


# ---------------------------------------------------------------------------
# 8. Comprehensive identity verification
# ---------------------------------------------------------------------------

def verify_all_identities(params: Dict[str, Any]) -> Dict[str, bool]:
    """Run all symbolic identity checks using module-level sympy symbols.

    Checks performed
    ----------------
    r_avg_identity
        (r_ask + r_bid) / 2 - r_avg simplifies to 0.
    quote_midpoint_identity
        Midpoint of posted quotes equals the average reservation price.
    spread_identity
        δ_ask + δ_bid equals the closed-form total-spread expression.
    reservation_convergence_at_T
        r_avg evaluated at t = T equals s (no inventory adjustment needed at maturity).

    Parameters
    ----------
    params : dict
        Reserved for future use; symbolic checks always use module-level symbols.

    Returns
    -------
    dict
        {'r_avg_identity': bool, 'quote_midpoint_identity': bool,
         'spread_identity': bool, 'reservation_convergence_at_T': bool}
    """
    s, q, t, gamma, sigma, T, k = (
        s_sym, q_sym, t_sym, gamma_sym, sigma_sym, T_sym, k_sym
    )

    # --- r_avg_identity: (r_ask + r_bid) / 2 == r_avg -----------------------
    r_ask, r_bid = reservation_prices_finite(s, q, t, gamma, sigma, T)
    r_avg = reservation_price_average(s, q, t, gamma, sigma, T)
    r_avg_check = simplify((r_ask + r_bid) / 2 - r_avg) == 0

    # --- quote_midpoint_identity ----------------------------------------------
    quote_mid_check = verify_quote_midpoint_equals_reservation(
        s, q, t, gamma, sigma, T, k
    )

    # --- spread_identity: δ_ask + δ_bid == spread_formula --------------------
    delta_ask, delta_bid = transformed_quote_offsets_exponential(s, q, t, gamma, sigma, T, k)
    spread = spread_identity(q, t, gamma, sigma, T, k)
    spread_check = simplify(delta_ask + delta_bid - spread) == 0

    # --- reservation_convergence_at_T: r_avg(t=T) == s ----------------------
    r_at_T = r_avg.subs(t_sym, T_sym)
    convergence_check = simplify(r_at_T - s) == 0

    return {
        'r_avg_identity': bool(r_avg_check),
        'quote_midpoint_identity': bool(quote_mid_check),
        'spread_identity': bool(spread_check),
        'reservation_convergence_at_T': bool(convergence_check),
    }


# ---------------------------------------------------------------------------
# 9. Asymptotic coefficients
# ---------------------------------------------------------------------------

def asymptotic_coefficients(s, t, gamma, sigma, T) -> Dict[str, sp.Expr]:
    """Return coefficients from the asymptotic expansion of the value function.

    The frozen-inventory value function satisfies:
        log(-v) / (-γ) = x + q·s - (γ·q²·σ²·τ) / 2

    Treating this as a polynomial in q, the coefficients of the expansion are:

        θ⁰ = 0           (constant — absorbed into the cash variable x)
        θ¹ = s            (first-order: mid-price, the linear drift per unit q)
        θ² = ½·γ·σ²·τ    (second-order: quadratic risk penalty per unit q²)

    Parameters
    ----------
    s : sympy expression
        Mid-price symbol.
    t : sympy expression
        Current time symbol.
    gamma : sympy expression
        Risk-aversion symbol.
    sigma : sympy expression
        Volatility symbol.
    T : sympy expression
        Terminal time symbol.

    Returns
    -------
    dict
        {'theta_0': expr, 'theta_1': expr, 'theta_2': expr}
    """
    tau = T - t
    return {
        'theta_0': sp.Integer(0),
        'theta_1': s,
        'theta_2': Rational(1, 2) * sigma**2 * gamma * tau,
    }


# ---------------------------------------------------------------------------
# 10. Numeric evaluation
# ---------------------------------------------------------------------------

def evaluate_formulas_numeric(params: Dict[str, float]) -> Dict[str, float]:
    """Evaluate all key market-making formulas at a concrete parameter set.

    Default parameter grid (overridden by ``params``):
        s=100, q=0, t=0, γ=0.1, σ=2, T=1, k=1.5, ω=0.5

    Parameters
    ----------
    params : dict
        Optional overrides for any of: s, q, t, gamma, sigma, T, k, omega.

    Returns
    -------
    dict
        Numeric float values for: r_ask, r_bid, r_avg, delta_ask, delta_bid, spread.
    """
    defaults = dict(s=100.0, q=0.0, t=0.0, gamma=0.1, sigma=2.0, T=1.0, k=1.5, omega=0.5)
    defaults.update(params)
    p = defaults

    sub = {
        s_sym: p['s'], q_sym: p['q'], t_sym: p['t'],
        gamma_sym: p['gamma'], sigma_sym: p['sigma'], T_sym: p['T'],
        k_sym: p['k'], omega_sym: p['omega'],
    }

    r_ask_expr, r_bid_expr = reservation_prices_finite(
        s_sym, q_sym, t_sym, gamma_sym, sigma_sym, T_sym
    )
    r_avg_expr = reservation_price_average(
        s_sym, q_sym, t_sym, gamma_sym, sigma_sym, T_sym
    )
    da_expr, db_expr = transformed_quote_offsets_exponential(
        s_sym, q_sym, t_sym, gamma_sym, sigma_sym, T_sym, k_sym
    )
    spread_expr = spread_identity(q_sym, t_sym, gamma_sym, sigma_sym, T_sym, k_sym)

    return {
        'r_ask':      float(r_ask_expr.subs(sub)),
        'r_bid':      float(r_bid_expr.subs(sub)),
        'r_avg':      float(r_avg_expr.subs(sub)),
        'delta_ask':  float(da_expr.subs(sub)),
        'delta_bid':  float(db_expr.subs(sub)),
        'spread':     float(spread_expr.subs(sub)),
    }


# ---------------------------------------------------------------------------
# 11. Intensity monotonicity check
# ---------------------------------------------------------------------------

def check_intensity_monotonicity(A: float, k: float, delta_range: np.ndarray) -> bool:
    """Verify that λ(δ) = A·exp(-k·δ) is strictly decreasing over delta_range.

    For k > 0 the derivative dλ/dδ = -A·k·exp(-k·δ) < 0 everywhere (when A > 0),
    so the function should be strictly monotonically decreasing.

    Parameters
    ----------
    A : float
        Arrival-rate scale factor (A > 0).
    k : float
        Decay coefficient of the intensity function (k > 0).
    delta_range : np.ndarray
        Sorted array of quote-offset values at which to evaluate λ.

    Returns
    -------
    bool
        True if λ is strictly decreasing across all consecutive pairs in delta_range.
    """
    intensities = A * np.exp(-k * delta_range)
    return bool(np.all(np.diff(intensities) < 0))


# ---------------------------------------------------------------------------
# 12. Inventory effect direction
# ---------------------------------------------------------------------------

def inventory_effect_direction(
    s: float,
    q_long: float,
    q_short: float,
    gamma: float,
    sigma: float,
    tau: float,
) -> Dict[str, bool]:
    """Verify the directional effect of inventory on the reservation price.

    The average reservation price is r = s - q·γ·σ²·τ:
    - Long inventory (q > 0): r < s (market-maker lowers quotes to shed shares).
    - Short inventory (q < 0): r > s (market-maker raises quotes to acquire shares).

    Parameters
    ----------
    s : float
        Current mid-price.
    q_long : float
        A positive inventory level (q_long > 0).
    q_short : float
        A negative inventory level (q_short < 0).
    gamma : float
        Absolute risk-aversion coefficient.
    sigma : float
        Mid-price volatility.
    tau : float
        Time remaining (T - t).

    Returns
    -------
    dict
        {'long_inventory_shifts_down': bool, 'short_inventory_shifts_up': bool}
    """
    r_long  = s - q_long  * gamma * sigma**2 * tau
    r_short = s - q_short * gamma * sigma**2 * tau
    return {
        'long_inventory_shifts_down': bool(r_long < s),
        'short_inventory_shifts_up':  bool(r_short > s),
    }
