import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import SimConfig
from src.simulator import run_monte_carlo, run_monte_carlo_paired, compute_summary_stats, run_illustrative_path
from src.strategies import reservation_price, inventory_aware_quotes, symmetric_quotes_dynamic, total_spread

BENCHMARK_VARIANTS = ['symmetric_dynamic', 'symmetric_constant']  # Axis A
FILL_MODELS = ['bernoulli', 'bernoulli_clipped', 'poisson']         # Axis B
SIMULT_FILL = [True, False]                                          # Axis C
DELTA_FLOOR = [False, True]                                          # Axis D
EVENT_ORDER = ['fills_then_price', 'price_then_fills']               # Axis E

BASELINE = {
    'strategy_sym': 'symmetric_dynamic',
    'fill_model': 'bernoulli',
    'allow_simultaneous_fills': True,
    'floor_negative_deltas': False,
    'event_order': 'fills_then_price',
}

AXIS_LABELS = {
    'A': 'Benchmark',
    'B': 'Fill Model',
    'C': 'Simult. Fills',
    'D': 'Delta Floor',
    'E': 'Event Order',
}


def run_baseline(config, results_dir):
    results = {}
    for gamma in config.gamma_values:
        inv_result = run_monte_carlo(
            'inventory_aware',
            gamma=gamma,
            config=config,
            seed=42,
            fill_model=BASELINE['fill_model'],
            allow_simultaneous_fills=BASELINE['allow_simultaneous_fills'],
            floor_negative_deltas=BASELINE['floor_negative_deltas'],
            event_order=BASELINE['event_order'],
        )
        sym_result = run_monte_carlo(
            BASELINE['strategy_sym'],
            gamma=gamma,
            config=config,
            seed=42,
            fill_model=BASELINE['fill_model'],
            allow_simultaneous_fills=BASELINE['allow_simultaneous_fills'],
            floor_negative_deltas=BASELINE['floor_negative_deltas'],
            event_order=BASELINE['event_order'],
        )
        results[gamma] = (inv_result, sym_result)
    return results


def run_axis_sensitivity(config, results_dir):
    axes = {
        'A': ('strategy_sym', BENCHMARK_VARIANTS),
        'B': ('fill_model', FILL_MODELS),
        'C': ('allow_simultaneous_fills', SIMULT_FILL),
        'D': ('floor_negative_deltas', DELTA_FLOOR),
        'E': ('event_order', EVENT_ORDER),
    }

    axis_results = {}

    for axis_name, (param, variants) in axes.items():
        axis_results[axis_name] = {}

        for variant in variants:
            settings = dict(BASELINE)
            settings[param] = variant
            variant_key = str(variant)
            axis_results[axis_name][variant_key] = {}

            for gamma in config.gamma_values:
                inv_result = run_monte_carlo(
                    'inventory_aware',
                    gamma=gamma,
                    config=config,
                    seed=42,
                    fill_model=settings['fill_model'],
                    allow_simultaneous_fills=settings['allow_simultaneous_fills'],
                    floor_negative_deltas=settings['floor_negative_deltas'],
                    event_order=settings['event_order'],
                )
                sym_result = run_monte_carlo(
                    settings['strategy_sym'],
                    gamma=gamma,
                    config=config,
                    seed=42,
                    fill_model=settings['fill_model'],
                    allow_simultaneous_fills=settings['allow_simultaneous_fills'],
                    floor_negative_deltas=settings['floor_negative_deltas'],
                    event_order=settings['event_order'],
                )
                inv_stats = compute_summary_stats(inv_result)
                sym_stats = compute_summary_stats(sym_result)
                axis_results[axis_name][variant_key][gamma] = (inv_stats, sym_stats)

    return axis_results


def compute_diagnostics_summary(baseline_results):
    rows = []
    for gamma, (inv_result, sym_result) in baseline_results.items():
        for result, strategy in [(inv_result, 'inventory_aware'), (sym_result, 'symmetric_dynamic')]:
            diag = result.diagnostics
            total_steps = diag.total_steps if diag.total_steps > 0 else 1
            total_paths = diag.total_paths if diag.total_paths > 0 else 1
            rows.append({
                'gamma': gamma,
                'strategy': strategy,
                'frac_lambda_dt_gt1': diag.lambda_dt_gt_1_count / total_steps,
                'frac_paths_simult_fill': diag.simultaneous_fill_count / total_paths,
                'frac_neg_delta_ask': diag.negative_delta_ask_count / total_steps,
                'frac_neg_delta_bid': diag.negative_delta_bid_count / total_steps,
            })
    return pd.DataFrame(rows)


def plot_sensitivity_analysis(axis_results, results_dir):
    config = SimConfig()
    gammas = config.gamma_values
    axes_names = list(axis_results.keys())

    n_axes = len(axes_names)
    n_gammas = len(gammas)

    fig, grid = plt.subplots(n_axes, n_gammas, figsize=(4 * n_gammas, 3 * n_axes),
                             squeeze=False)

    for i, axis_name in enumerate(axes_names):
        for j, gamma in enumerate(gammas):
            ax = grid[i][j]
            variants = list(axis_results[axis_name].keys())
            x = range(len(variants))
            width = 0.35

            inv_std = [axis_results[axis_name][v][gamma][0]['std_profit'] for v in variants]
            sym_std = [axis_results[axis_name][v][gamma][1]['std_profit'] for v in variants]

            ax.bar([xi - width / 2 for xi in x], inv_std, width,
                   label='Inv-Aware', color='steelblue')
            ax.bar([xi + width / 2 for xi in x], sym_std, width,
                   label='Symmetric', color='darkorange')

            ax.set_xticks(list(x))
            ax.set_xticklabels(variants, rotation=20, ha='right', fontsize=7)
            ax.set_title(f'Axis {axis_name} ({AXIS_LABELS[axis_name]})\ngamma={gamma}', fontsize=8)
            ax.set_ylabel('std(Profit)', fontsize=7)

            if i == 0 and j == 0:
                ax.legend(fontsize=7)

    fig.suptitle('Sensitivity Analysis: std(Profit) by Axis and Gamma', fontsize=11)
    fig.tight_layout()
    fig.savefig(results_dir / 'exp3_sensitivity_analysis.png', dpi=120)
    plt.close(fig)


def save_robustness_results(baseline_results, axis_results, diagnostics, results_dir):
    diagnostics.to_csv(results_dir / 'exp3_diagnostics.csv', index=False)

    rows = []
    for axis, variants_dict in axis_results.items():
        for variant, gammas_dict in variants_dict.items():
            for gamma, (inv_stats, sym_stats) in gammas_dict.items():
                rows.append({
                    'axis': axis,
                    'variant': variant,
                    'gamma': gamma,
                    'strategy': 'inventory_aware',
                    'mean_profit': inv_stats['mean_profit'],
                    'std_profit': inv_stats['std_profit'],
                    'mean_inventory': inv_stats['mean_inventory'],
                    'std_inventory': inv_stats['std_inventory'],
                })
                rows.append({
                    'axis': axis,
                    'variant': variant,
                    'gamma': gamma,
                    'strategy': sym_stats['strategy_name'],
                    'mean_profit': sym_stats['mean_profit'],
                    'std_profit': sym_stats['std_profit'],
                    'mean_inventory': sym_stats['mean_inventory'],
                    'std_inventory': sym_stats['std_inventory'],
                })

    df = pd.DataFrame(rows, columns=['axis', 'variant', 'gamma', 'strategy',
                                     'mean_profit', 'std_profit',
                                     'mean_inventory', 'std_inventory'])
    df.to_csv(results_dir / 'exp3_axis_sensitivity.csv', index=False)


def print_robustness_conclusions(axis_results):
    config = SimConfig()
    gammas = config.gamma_values

    print('\nROBUSTNESS CONCLUSIONS:')

    for axis_name, variants_dict in axis_results.items():
        wins = 0
        total = 0
        for variant, gammas_dict in variants_dict.items():
            for gamma in gammas:
                inv_stats, sym_stats = gammas_dict[gamma]
                total += 1
                if inv_stats['std_profit'] < sym_stats['std_profit']:
                    wins += 1

        label = AXIS_LABELS.get(axis_name, axis_name)
        print(f'Axis {axis_name} ({label}): inv-aware beats sym in std_profit '
              f'for {wins}/{total} variant-gamma combinations')


def run_exp3_main():
    config = SimConfig()
    results_dir = Path(__file__).parent.parent / 'results'
    results_dir.mkdir(exist_ok=True)

    # Run baseline (paper-faithful)
    baseline_results = run_baseline(config, results_dir)

    # Run axis sensitivity analysis (one axis at a time)
    axis_results = run_axis_sensitivity(config, results_dir)

    # Compute diagnostics summary
    diagnostics = compute_diagnostics_summary(baseline_results)

    # Generate sensitivity plots
    plot_sensitivity_analysis(axis_results, results_dir)

    # Save results
    save_robustness_results(baseline_results, axis_results, diagnostics, results_dir)

    # Print conclusion
    print_robustness_conclusions(axis_results)

    return axis_results


if __name__ == '__main__':
    results = run_exp3_main()
