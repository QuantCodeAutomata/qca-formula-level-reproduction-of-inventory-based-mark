import numpy as np
from typing import Tuple


def reservation_price(S: float, q: float, gamma: float, sigma: float, tau: float) -> float:
    """Reservation (indifference) price: r = S - q * gamma * sigma^2 * tau."""
    return S - q * gamma * sigma ** 2 * tau


def inventory_aware_quotes(
    S: float, q: float, gamma: float, sigma: float, tau: float, k: float
) -> Tuple[float, float, float, float]:
    """
    Optimal Avellaneda-Stoikov quotes.

    Returns (delta_ask, delta_bid, p_ask, p_bid).
    Negative deltas are NOT clipped (paper-faithful).
    """
    base = (1.0 / gamma) * np.log(1.0 + gamma / k)
    skew = gamma * sigma ** 2 * tau / 2.0
    delta_ask = base + (1.0 - 2.0 * q) * skew
    delta_bid = base + (1.0 + 2.0 * q) * skew
    return delta_ask, delta_bid, S + delta_ask, S - delta_bid


def total_spread(gamma: float, sigma: float, tau: float, k: float) -> float:
    """Full optimal spread: gamma*sigma^2*tau + (2/gamma)*ln(1+gamma/k)."""
    return gamma * sigma ** 2 * tau + (2.0 / gamma) * np.log(1.0 + gamma / k)


def symmetric_quotes_dynamic(
    S: float, q: float, gamma: float, sigma: float, tau: float, k: float
) -> Tuple[float, float, float, float]:
    """
    Prose-faithful symmetric benchmark.

    Same total spread as inventory-aware but centered at mid-price.
    Returns (delta_ask_sym, delta_bid_sym, p_ask_sym, p_bid_sym).
    """
    h = 0.5 * total_spread(gamma, sigma, tau, k)
    return h, h, S + h, S - h


def symmetric_quotes_constant(
    S: float, q: float, gamma: float, k: float
) -> Tuple[float, float, float, float]:
    """
    Table-faithful symmetric benchmark.

    Constant spread = (2/gamma)*ln(1+gamma/k), independent of tau.
    Returns (delta_ask_sym, delta_bid_sym, p_ask_sym, p_bid_sym).
    """
    h_const = (1.0 / gamma) * np.log(1.0 + gamma / k)
    return h_const, h_const, S + h_const, S - h_const


def fill_intensity(delta: float, A: float, k: float) -> float:
    """Exponential fill intensity: lambda = A * exp(-k * delta)."""
    return A * np.exp(-k * delta)
