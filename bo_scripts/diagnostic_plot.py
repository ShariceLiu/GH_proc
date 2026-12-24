"""Diagnostic markers for BO regret curves; plotting never changes inference."""
import argparse
import json
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D


# Exact before/after runner hashes for the plotting-only update. No inference
# changes are exempted from checkpoint source validation.
PLOT_ONLY_HASH_PAIRS = {'bo_scripts/run_branin.py': [('21de017d6c9ad92567ae8ab1fbab0ab77daa8f1539fe1259990d2efc28cd4136', '0841c9d894f9576a6487fa5d23a6a412fba85b89da7b7c1b9713cc58d72b35dc')], 'bo_scripts/run_model_comparison.py': [('53a96acc8fe1825cfa1539f6a85ce42b1ed16d3a626b8f270da0a4e8712561e9', '41dd488627c8f9a896a448a27a827b507715301af268acd2d0ffcf8ce6589aab')]}


def sources_compatible(saved, current):
    return saved.keys() == current.keys() and all(
        saved[key] == value or (saved[key], value) in PLOT_ONLY_HASH_PAIRS.get(key, [])
        for key, value in current.items())


def step_status(folder, method, step):
    path = folder/f'step_{step:03d}'/'diagnostics.json'
    if not path.exists():
        return None
    diagnostic = json.loads(path.read_text())
    if method == 'map':
        gradient = diagnostic.get('selected_max_abs_gradient')
        return None if gradient is None else bool(np.isfinite(gradient) and gradient < 1e-4)
    return diagnostic.get('diagnostics_ok')


def plot_regret(ax, regret, folder, method, label):
    steps = np.arange(len(regret))
    line, = ax.plot(steps, regret, '-', label=label)
    color = line.get_color()
    ax.plot(steps[:1], regret[:1], 's', color=color, markersize=4)
    status = [step_status(folder, method, step) for step in steps[1:]]
    for value, marker in [(True, 'o'), (False, 'x'), (None, 'o')]:
        selected = np.array([s is value for s in status], dtype=bool)
        ax.plot(steps[1:][selected], np.asarray(regret)[1:][selected], linestyle='none',
                marker=marker, color=color, markersize=5 if value is False else 4,
                markeredgewidth=1.3, markerfacecolor='none' if value is None else color)


def diagnostic_legend(fig):
    handles = [Line2D([], [], color='black', linestyle='none', marker=marker,
                      markerfacecolor=face, markersize=5, label=label)
               for marker, face, label in [('o', 'black', 'Step diagnostic passed'),
                   ('x', 'black', 'Step diagnostic failed'), ('o', 'none', 'Diagnostic unavailable'),
                   ('s', 'black', 'Initial design')]]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .08, 1, 1))


def main():
    parser = argparse.ArgumentParser(description='Refresh comparison.png from saved BO data; no sampling.')
    parser.add_argument('folders', nargs='+', type=Path, help='Seed folders containing experiment.json')
    args = parser.parse_args()
    for folder in args.folders:
        config = json.loads((folder/'experiment.json').read_text())
        if config.get('kernel') == 'ARD Matern-5/2':
            from run_branin_matern import summarize
        elif np.asarray(config['initial_u']).ndim == 2:
            from run_branin import summarize
        else:
            from run_model_comparison import summarize
        summarize(folder, config)
        print(f'Updated {folder / "comparison.png"}')


if __name__ == '__main__':
    main()
