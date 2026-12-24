"""Phoneme power-scale comparison, assuming source values are natural logarithms.

This is an explicit sensitivity experiment: the public source does not specify
the logarithm base. exp(values) is not claimed to recover calibrated raw power.
"""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import skew
from threadpoolctl import threadpool_limits
import phoneme_plugin_experiment as original
from gasoline_plugin_experiment import arrays, digest, MODELS, SHARING
from shared_beta_plugin_experiment import write_json

SOURCE = original.SOURCE
OUTPUT = original.ROOT/'figure'/'phoneme_aa_power_plugin_five_splits'
SEEDS = original.SEEDS
CONTEXT_SEED = original.CONTEXT_SEED


def prepare():
    data = original.build_data(original.source_data())
    logs = data['y'].copy()
    data['y'] = np.exp(logs)
    assert np.isfinite(data['y']).all() and (data['y'] > 0).all()
    np.testing.assert_allclose(np.log(data['y']), logs, atol=1e-13)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT/'dataset.npz'
    if path.exists():
        old = arrays(path)
        for key in data:
            np.testing.assert_array_equal(old[key], data[key])
    else:
        np.savez_compressed(path, **data)
    for seed in SEEDS:
        old = arrays(original.OUTPUT/f'split_{seed}'/'split.npz')
        split = {key: old[key] for key in ('train_rows', 'test_rows', 'context_orders')}
        train = data['y'][split['train_rows']]
        scale = float(np.std(train-train.mean(0)))
        split['common_scale'] = np.asarray(scale)
        split['prior_center'] = np.log([.5, max(float(np.mean((train/scale).mean(0)**2)), .5), .01, 1., .04])
        folder = OUTPUT/f'split_{seed}'
        folder.mkdir(exist_ok=True)
        path = folder/'split.npz'
        if path.exists():
            saved = arrays(path)
            for key in split:
                np.testing.assert_array_equal(saved[key], split[key])
        else:
            np.savez_compressed(path, **split)
    settings = dict(transform='exp(source log-periodogram)',
        log_base_status='Natural logarithm ASSUMED, not established by source documentation.',
        source_documentation='https://hastie.su.domains/ElemStatLearn/datasets/phoneme.info.txt',
        reference_experiment=str(original.OUTPUT), dataset_sha256=digest(OUTPUT/'dataset.npz'),
        split_seeds=list(SEEDS), n_train_curves=40, n_test_curves=20, bins=128,
        context_counts=[15, 30], models=list(MODELS), sharing=list(SHARING),
        preprocessing='One training-only common scale; no log transform during fitting, no centering or per-curve normalization.',
        GHP_lambda=1., GHP_omega=1., STP_nu=5.,
        inference='Same multistart plug-in MAP pipeline and priors rule as logged experiment; all parameters refitted.',
        units='Exponentiated source units, not calibrated physical power.',
        scores='Held-out observed power; original-unit RMSE, NLPD, CRPS, coverage and width.')
    write_json(OUTPUT/'experiment.json', settings)
    diagnostics = []
    for name, values in [('source_log', logs), ('exp_source', data['y'])]:
        diagnostics.append(dict(scale=name, pooled_skewness=float(skew(values.ravel(), bias=False)),
            median_across_speakers_bin_skewness=float(np.median(skew(values, axis=0, bias=False))),
            minimum=float(values.min()), maximum=float(values.max())))
    pd.DataFrame(diagnostics).to_csv(OUTPUT/'skewness.csv', index=False)
    if not (OUTPUT/'scale_comparison.pdf').exists():
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, values, label in zip(axes, (logs, data['y']),
                                    ('Source log-periodogram', 'exp(source value)')):
            ax.plot(data['frequency_bin'], values[:6].T, lw=.8)
            ax.set(xlabel='Frequency-bin index', ylabel=label,
                   title='Same first six selected speakers')
        fig.tight_layout()
        fig.savefig(OUTPUT/'scale_comparison.pdf')
        plt.close(fig)
    (OUTPUT/'method.txt').write_text(
        'POWER-SCALE SENSITIVITY EXPERIMENT\n\n'
        'Natural log is an UNVERIFIED assumption: use exp(source value), not 10**value or 10**(value/10).\n'
        'The source documentation says log-periodogram without specifying the base.\n'
        'These are exponentiated source units, not verified calibrated spectral power.\n'
        'Exactly the same speakers, frequency bins, five splits, and context orders as the logged experiment.\n'
        'Refit every model on transformed training data, never exponentiate predictions from a logged model.\n'
        'Retain fixed lambda=omega=1 and nu=5. Both shared and individual functions.\n'
        'Same training-only scale and prior rule, 12/24 MAP starts; integrate test W after plugging in functions.\n'
        'No positivity constraint: predictive distributions can assign probability to negative power.\n'
        'Scores on log and power scales are not numerically comparable; compare models within each scale.\n'
        'Across-split mean and sample SD are descriptive because splits overlap.\n'
        'See the original phoneme method.txt for full inference definitions.\n', encoding='utf-8')
    return data


def validate_design(data, seeds=SEEDS):
    expected = original.build_data(original.source_data())
    np.testing.assert_array_equal(data['y'], np.exp(expected['y']))
    for key in expected:
        if key != 'y':
            np.testing.assert_array_equal(data[key], expected[key])
    for seed in seeds:
        new = arrays(OUTPUT/f'split_{seed}'/'split.npz')
        old = arrays(original.OUTPUT/f'split_{seed}'/'split.npz')
        for key in ('train_rows', 'test_rows', 'context_orders'):
            np.testing.assert_array_equal(new[key], old[key])
        assert not np.intersect1d(data['speaker_ids'][new['train_rows']], data['speaker_ids'][new['test_rows']]).size
    return dict(same_splits_and_contexts_as_logged=True, speaker_disjoint=True,
                transform_checked=True, log_base_assumed=True)


def summarize(data):
    original.pipeline.summarize(data, output=OUTPUT, seeds=SEEDS,
        caption=r'Phoneme aa power-scale sensitivity experiment: $y=\exp(y_{\log})$, assuming natural logarithms. '
        r'Mean $\pm$ sample SD over the same five speaker-disjoint 40/20 splits as the logged comparison. '
        r'128 bins per curve; 15 or 30 revealed. Plug-in MAP functions and hyperparameters; fixed mixing parameters.',
        table_label='phoneme_aa_power_plugin', coordinate_key='frequency_bin',
        xlabel='Frequency-bin index', ylabel='Spectral power (assumed natural log)')
    # Compact table in a fixed display unit only: likelihoods remain scored in
    # exponentiated source units, and fitting still uses training-only scales.
    summary = pd.read_csv(OUTPUT/'scores.csv')
    names = dict(gp=r'GP $\mu$', stp=r'STP + GP $\mu$', ghp_mu=r'GHP $\mu$', ghp_beta=r'GHP $\beta$')
    lines = [r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Phoneme aa: exponentiated source values (natural-log assumption). '
        r'Mean $\pm$ sample SD over five speaker-disjoint splits. RMSE and CRPS are displayed '
        r'in units of $10^9$; NLPD uses unscaled exponentiated source units.}',
        r'\begin{tabular}{rllrrrr}', r'\toprule',
        r'Observed & Model & Function & RMSE/$10^9$ & NLPD & CRPS/$10^9$ & Coverage (\%) \\', r'\midrule']
    for count in (15, 30):
        for sharing in SHARING:
            for model in MODELS:
                row = summary[(summary.context_count == count) & (summary.sharing == sharing) & (summary.model == model)].iloc[0]
                values = [f'${row[m+"_mean"]*s:.3f} \\pm {row[m+"_sd"]*s:.3f}$' for m, s in
                          [('y_rmse', 1e-9), ('y_nlpd', 1.), ('y_crps', 1e-9), ('y_coverage_95', 100.)]]
                lines.append(f'{count} & {names[model]} & {sharing.capitalize()} & '+ ' & '.join(values)+r' \\')
            lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.extend([r'\end{tabular}', r'\end{table}'])
    (OUTPUT/'comparison_compact.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    from GH_fixed_function import marginal_distribution
    support = []
    for seed in SEEDS:
        split = arrays(OUTPUT/f'split_{seed}'/'split.npz')
        for sharing in SHARING:
            for model in MODELS:
                for count in (15, 30):
                    for row in split['test_rows']:
                        pred = arrays(OUTPUT/f'split_{seed}'/sharing/model/f'context_{count}'/f'curve_{row+1:02d}.npz')
                        pred['mixing'] = str(pred['mixing'])
                        pred['y_scale_cov'] = np.diag(pred['y_scale_var'])
                        held = pred['test_ids']
                        negative_mass = marginal_distribution(pred, 'y').cdf(np.zeros(len(data['x'])))
                        support.append(dict(seed=seed, sharing=sharing, model=model, context_count=count,
                            curve=int(row+1), negative_probability=float(negative_mass[held].mean()),
                            negative_mean_fraction=float(np.mean(pred['y_mean'][held] < 0))))
    frame = pd.DataFrame(support)
    frame.to_csv(OUTPUT/'support_per_curve.csv', index=False)
    split_support = frame.groupby(['seed', 'sharing', 'model', 'context_count'])[['negative_probability', 'negative_mean_fraction']].mean()
    split_support.groupby(['sharing', 'model', 'context_count']).agg(['mean', 'std']).to_csv(OUTPUT/'support_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'prepare', 'run', 'summarize', 'validate'], default='all')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--sharing', choices=SHARING)
    parser.add_argument('--model', choices=MODELS)
    args = parser.parse_args()
    data = prepare()
    validate_design(data)
    if args.stage in ('all', 'run'):
        for seed in SEEDS if args.seed is None else (args.seed,):
            for sharing in SHARING if args.sharing is None else (args.sharing,):
                for model in MODELS if args.model is None else (args.model,):
                    folder, split, fit = original.pipeline.fit_case(data, seed, sharing, model, output=OUTPUT)
                    original.pipeline.predict_case(data, seed, sharing, model, folder, split, fit)
    if args.stage in ('all', 'summarize'):
        summarize(data)
    if args.stage in ('all', 'validate'):
        from validate_gasoline_plugin import validate
        validate(SEEDS if args.seed is None else (args.seed,), experiment=sys.modules[__name__])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
