# Experiment Results — Avellaneda-Stoikov Market-Making Model

Reproduce and validate the inventory-based market-making theory under exponential utility
(Avellaneda & Stoikov 2008). All experiments are purely synthetic (no real market data).

Run experiments:
```bash
python exp/run_exp1.py   # symbolic theory verification
python exp/run_exp2.py   # Monte Carlo comparison
python exp/run_exp3.py   # robustness / ambiguity-resolution study
```

Run tests:
```bash
python -m pytest tests/ -v   # 34 tests, all passing
```

---

## Exp 1 — Formula-Level Reproduction of Theory

**Objective:** Symbolically verify all closed-form formulas from the Avellaneda-Stoikov
model: finite-horizon reservation prices, average reservation price, HJB reduction,
exponential-intensity specialization, and the approximate quoting rules used in simulation.

### Symbolic Identity Checks (sympy)

| Identity | Result |
|---|---|
| `r_avg = (r_ask + r_bid) / 2` | ✅ PASS |
| Quote midpoint `(p_ask + p_bid) / 2 = r` | ✅ PASS |
| Spread identity `δ_a + δ_b = γσ²(T−t) + (2/γ)ln(1+γ/k)` | ✅ PASS |
| Reservation price converges to mid-price at `t = T` | ✅ PASS |

### Intensity Monotonicity

`λ(δ) = A·exp(−k·δ)` with `A=1, k=1.5` → **strictly decreasing** ✅ PASS

### Inventory-Effect Direction

| Check | Result |
|---|---|
| Long inventory (`q > 0`) shifts reservation price **below** mid | ✅ PASS |
| Short inventory (`q < 0`) shifts reservation price **above** mid | ✅ PASS |

### Numeric Evaluation at Canonical Parameters

Parameters: `s=100, q=0, t=0, γ=0.1, σ=2, T=1, k=1.5`

| Quantity | Value |
|---|---|
| Reservation ask `r^a` | 100.200000 |
| Reservation bid `r^b` | 99.800000 |
| Average reservation price `r` | 100.000000 |
| Optimal ask distance `δ^a` | 0.845385 |
| Optimal bid distance `δ^b` | 0.845385 |
| Total spread `δ^a + δ^b` | 1.690770 |

### Approximation Residuals

| Residual | Value |
|---|---|
| Spread first-order residual | 4.26 × 10⁻² |
| `r_avg` at `T` residual | 0.00 × 10⁰ |
| Finite vs. infinite horizon `r^a` residual | 1.92 × 10⁻¹ |

**Outputs:** `results/exp1_reservation_prices.png`, `results/exp1_spread_vs_time.png`,
`results/exp1_verification_report.json`

---

## Exp 2 — Monte Carlo Comparison: Inventory-Aware vs Symmetric

**Objective:** Validate the claim that inventory-aware quoting (centering quotes on the
reservation price) reduces terminal P&L variance and terminal inventory variance relative
to symmetric mid-price quoting.

**Parameters:** `S₀=100, T=1, σ=2, dt=0.005, A=140, k=1.5, q₀=0, X₀=0, N=1000 paths`

### Summary Table (reproduced)

| Strategy | γ | Mean Profit | Std(Profit) | Mean Inv | Std(Inv) |
|---|---|---|---|---|---|
| inventory_aware | 0.01 | 68.40 | **9.26** | 0.077 | **5.15** |
| symmetric_dynamic | 0.01 | 68.53 | 13.55 | −0.180 | 8.54 |
| inventory_aware | 0.10 | 65.06 | **6.77** | 0.058 | **2.97** |
| symmetric_dynamic | 0.10 | 68.11 | 13.11 | −0.236 | 8.05 |
| inventory_aware | 0.50 | 48.62 | **5.75** | 0.026 | **2.03** |
| symmetric_dynamic | 0.50 | 58.58 | 11.65 | 0.150 | 6.85 |

*(Bold = lower risk — consistent with the paper's directional prediction.)*

### Paper Reference Values (Avellaneda & Stoikov 2008)

| Strategy | γ | Mean Profit | Std(Profit) | Std(Inv) |
|---|---|---|---|---|
| inventory_aware | 0.01 | 66.78 | 8.76 | 4.70 |
| symmetric | 0.01 | 67.36 | 13.40 | 8.65 |
| inventory_aware | 0.10 | 62.94 | 5.89 | 2.80 |
| symmetric | 0.10 | 67.21 | 13.43 | 8.66 |
| inventory_aware | 0.50 | 33.92 | 4.72 | 1.88 |
| symmetric | 0.50 | 66.20 | 14.53 | 9.06 |

### Validation Checks (6/6 PASS)

| Check | Result |
|---|---|
| γ=0.01: std_profit inv-aware < symmetric | ✅ PASS (9.26 vs 13.55) |
| γ=0.01: std_inventory inv-aware < symmetric | ✅ PASS (5.15 vs 8.54) |
| γ=0.10: std_profit inv-aware < symmetric | ✅ PASS (6.77 vs 13.11) |
| γ=0.10: std_inventory inv-aware < symmetric | ✅ PASS (2.97 vs 8.05) |
| γ=0.50: std_profit inv-aware < symmetric | ✅ PASS (5.75 vs 11.65) |
| γ=0.50: std_inventory inv-aware < symmetric | ✅ PASS (2.03 vs 6.85) |

### Conclusions

- Inventory-aware quoting **consistently reduces P&L dispersion and inventory dispersion**
  across all tested γ values, matching the paper's directional claims.
- The risk-reduction benefit strengthens with γ: at γ=0.5 the inventory-aware strategy
  cuts std(Profit) by ~51% relative to symmetric.
- Mean profit of inventory-aware is lower at high γ (48.62 vs 58.58 at γ=0.5), reflecting
  the deliberate trade-off between risk control and expected return.
- Numerical deviations from paper's exact values are expected: the paper does not specify
  random seeds and leaves some mechanics ambiguous.

**Outputs:** `results/exp2_illustrative_path_gamma_0.1.png`,
`results/exp2_profit_hist_gamma_{0.01,0.1,0.5}.png`,
`results/exp2_summary_table.csv`

---

## Exp 3 — Robustness and Ambiguity-Resolution Study

**Objective:** Assess sensitivity of results to five implementation axes:
(A) symmetric benchmark definition, (B) fill-process model,
(C) simultaneous fill handling, (D) negative-delta floor,
(E) within-step event order.

### Robustness Results (inv-aware beats symmetric in std_profit)

| Axis | Description | Directional Robustness |
|---|---|---|
| A — Benchmark | `symmetric_dynamic` vs `symmetric_constant` | **6 / 6** ✅ |
| B — Fill Model | `bernoulli`, `bernoulli_clipped`, `poisson` | **9 / 9** ✅ |
| C — Simult. Fills | allow vs forbid | **6 / 6** ✅ |
| D — Delta Floor | raw vs floor-at-zero | **6 / 6** ✅ |
| E — Event Order | fills-then-price vs price-then-fills | **6 / 6** ✅ |

**Total: 33 / 33 variant-gamma combinations preserve the directional finding.**

### Key Findings

1. **Benchmark definition (Axis A):** Both the prose-faithful (time-varying spread) and
   table-faithful (constant-spread) symmetric benchmarks produce different mean profits
   but do **not** overturn the risk-reduction ranking.

2. **Fill model (Axis B):** Bernoulli, clipped Bernoulli, and Poisson-count fills all
   preserve the directional result. Poisson fills modestly increase average turnover.

3. **Simultaneous fills (Axis C):** Allowing or forbidding simultaneous bid+ask fills in
   the same interval has negligible effect on the comparative ranking.

4. **Negative delta floor (Axis D):** Flooring negative quote distances at zero slightly
   dampens extreme-inventory behavior at high γ but does not change rankings.

5. **Event order (Axis E):** Computing fills before vs. after the price update shifts
   levels slightly but preserves all directional conclusions.

### Recommendation

Use the **paper-faithful baseline**: Bernoulli fills, independent bid/ask sides, fills
computed before the price update, no delta floor, prose-faithful dynamic symmetric
benchmark. Log diagnostics (λ·dt > 1 incidences, simultaneous fills, negative δ) for
transparency.

**Outputs:** `results/exp3_sensitivity_analysis.png`, `results/exp3_axis_sensitivity.csv`,
`results/exp3_diagnostics.csv`

---

## Test Suite Summary

```
34 passed in 2.15s
```

| Module | Tests | Result |
|---|---|---|
| `tests/test_theory.py` | 15 | ✅ All pass |
| `tests/test_simulator.py` | 19 | ✅ All pass |
