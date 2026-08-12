import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import SimConfig
from src.simulator import run_monte_carlo, run_monte_carlo_paired, compute_summary_stats, run_illustrative_path
from src.strategies import reservation_price, inventory_aware_quotes, symmetric_quotes_dynamic, total_spread


def plot_profit_histograms(inv_result, sym_result, gamma, results_dir):
    inv_profits = inv_result.terminal_profits
    sym_profits = sym_result.terminal_profits

    inv_mean = inv_profits.mean()
    inv_std = inv_profits.std()
    sym_mean = sym_profits.mean()
    sym_std = sym_profits.std()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(inv_profits, bins=30, alpha=0.6, color='steelblue',
            label=f'Inv-Aware: μ={inv_mean:.1f}, σ={inv_std:.1f}')
    ax.hist(sym_profits, bins=30, alpha=0.6, color='darkorange',
            label=f'Symmetric: μ={sym_mean:.1f}, σ={sym_std:.1f}')

    ax.axvline(inv_mean, color='steelblue', linestyle='--', linewidth=1.5)
    ax.axvline(sym_mean, color='darkorange', linestyle='--', linewidth=1.5)

    ax.set_title(f'Terminal Profit Distribution (gamma={gamma})')
    ax.set_xlabel('Terminal Profit')
    ax.set_ylabel('Count')
    ax.legend()

    fig.tight_layout()
    fig.savefig(results_dir / f'exp2_profit_hist_gamma_{gamma}.png', dpi=120)
    plt.close(fig)


def plot_illustrative_path(config, gamma, results_dir):
    path = run_illustrative_path(gamma=gamma, config=config, seed=123)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(path['time'], path['S'], color='blue', label='S_t (mid-price)')
    axes[0].plot(path['time'], path['r'], color='orange', linestyle='--', label='r_t (reservation)')
    axes[0].plot(path['time'], path['p_ask'], color='green', label='p_ask_t')
    axes[0].plot(path['time'], path['p_bid'], color='red', label='p_bid_t')
    axes[0].set_ylabel('Price')
    axes[0].legend(fontsize=8)

    axes[1].plot(path['time'], path['q'], color='purple')
    axes[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axes[1].set_ylabel('Inventory q_t')

    wealth = path['X'] + path['q'] * path['S']
    axes[2].plot(path['time'], wealth, color='darkgreen')
    axes[2].set_ylabel('Wealth X_t + q_t·S_t')
    axes[2].set_xlabel('Time')

    fig.suptitle(f'Illustrative Path (gamma={gamma})')
    fig.tight_layout()
    fig.savefig(results_dir / f'exp2_illustrative_path_gamma_{gamma}.png', dpi=120)
    plt.close(fig)


def save_summary_table(all_results, results_dir):
    df = pd.DataFrame(all_results)
    df = df.rename(columns={'strategy_name': 'Strategy'})
    df = df[['Strategy', 'gamma', 'mean_profit', 'std_profit', 'mean_inventory', 'std_inventory']]

    csv_path = results_dir / 'exp2_summary_table.csv'
    df.to_csv(csv_path, index=False)

    print('\nSummary Table:')
    print(df.to_string(index=False))

    return df


def validate_results(all_results):
    config = SimConfig()
    validation = {}

    print('\nVALIDATION:')

    for gamma in config.gamma_values:
        inv = next(r for r in all_results if r['gamma'] == gamma and r['strategy_name'] == 'inventory_aware')
        sym = next(r for r in all_results if r['gamma'] == gamma and r['strategy_name'] == 'symmetric_dynamic')

        std_profit_ok = inv['std_profit'] < sym['std_profit']
        std_inv_ok = inv['std_inventory'] < sym['std_inventory']

        validation[f'gamma_{gamma}_std_profit'] = std_profit_ok
        validation[f'gamma_{gamma}_std_inventory'] = std_inv_ok

        print(f'  gamma={gamma}: std_profit inv < sym  -> {"PASS" if std_profit_ok else "FAIL"}  '
              f'({inv["std_profit"]:.2f} vs {sym["std_profit"]:.2f})')
        print(f'  gamma={gamma}: std_inventory inv < sym -> {"PASS" if std_inv_ok else "FAIL"}  '
              f'({inv["std_inventory"]:.2f} vs {sym["std_inventory"]:.2f})')

    return validation


def run_exp2_main():
    config = SimConfig()
    results_dir = Path(__file__).parent.parent / 'results'
    results_dir.mkdir(exist_ok=True)

    all_results = []

    for gamma in config.gamma_values:  # [0.01, 0.1, 0.5]
        # Run paired simulation (common random numbers)
        inv_result, sym_result = run_monte_carlo_paired(
            gamma=gamma,
            config=config,
            seed=42,
            strategy_inv='inventory_aware',
            strategy_sym='symmetric_dynamic',
        )

        inv_stats = compute_summary_stats(inv_result)
        sym_stats = compute_summary_stats(sym_result)

        all_results.append(inv_stats)
        all_results.append(sym_stats)

        # Print results
        print(f'\ngamma={gamma}')
        print(f'Inventory-Aware: profit={inv_stats["mean_profit"]:.2f} +/- {inv_stats["std_profit"]:.2f}, '
              f'inv={inv_stats["mean_inventory"]:.3f} +/- {inv_stats["std_inventory"]:.2f}')
        print(f'Symmetric:       profit={sym_stats["mean_profit"]:.2f} +/- {sym_stats["std_profit"]:.2f}, '
              f'inv={sym_stats["mean_inventory"]:.3f} +/- {sym_stats["std_inventory"]:.2f}')

        # Plot profit histograms
        plot_profit_histograms(inv_result, sym_result, gamma, results_dir)

    # Plot illustrative path for gamma=0.1
    plot_illustrative_path(config, gamma=0.1, results_dir=results_dir)

    # Save summary table
    save_summary_table(all_results, results_dir)

    return all_results


if __name__ == '__main__':
    results = run_exp2_main()
    validate_results(results)
