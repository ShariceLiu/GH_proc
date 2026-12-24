"""Conditional W posterior at the saved log-coordinate hyperparameter MAP modes."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from red_wine_gp_tp_hmc import OUT, SEEDS, Posterior


def main():
    dest = OUT/'W_posterior'
    dest.mkdir(exist_ok=True)
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
    for seed, ax in zip(SEEDS, axes):
        root = OUT/f'split_{seed}'
        with np.load(root/'dataset.npz') as d:
            target = Posterior(d['x_scaled'][d['train']], d['y_scaled'][d['train']], 'tp')
        saved = json.loads((root/'tp/initialization.json').read_text())
        mode = np.asarray(saved['mode'])
        value, gradient = target.evaluate(mode)
        assert np.max(np.abs(gradient)) < 1e-3, 'Saved mode is not sufficiently stationary'
        evaluated = target.evaluate(mode, False)
        nu, q, n = evaluated['nu'], evaluated['b'], target.n
        a, b = (nu+n)/2, (nu-2+q)/2
        dist = stats.invgamma(a, scale=b)
        mean, var = b/(a-1), b*b/((a-1)**2*(a-2))
        np.testing.assert_allclose([mean, var], dist.stats(moments='mv'), rtol=1e-12)
        low, high = dist.ppf([.025, .975])
        np.testing.assert_allclose(dist.cdf([low, high]), [.025, .975], atol=1e-12)
        rows.append(dict(seed=seed, n=n, nu_map=nu, q=q, prior_shape=nu/2,
            prior_scale=(nu-2)/2, posterior_shape=a, posterior_scale=b,
            W_mean=mean, W_sd=np.sqrt(var), W_cv=np.sqrt(var)/mean,
            W_q025=low, W_q975=high, predictive_df=nu+n,
            max_abs_map_gradient=float(np.max(np.abs(gradient))),
            p_within_10percent_mean=float(dist.cdf(1.1*mean)-dist.cdf(.9*mean))))
        grid = np.linspace(.01, max(2., high*1.2), 1200)
        ax.plot(grid, stats.invgamma.pdf(grid, nu/2, scale=(nu-2)/2), '--', label='Prior at MAP nu')
        ax.plot(grid, dist.pdf(grid), label='Posterior at MAP')
        ax.axvline(mean, color='k', lw=.6)
        ax.set(xlabel='W', title=f'Split {seed}')
    axes[0].set_ylabel('Density')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(dest/'map_conditional.pdf')
    plt.close(fig)
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/'map_conditional.csv', index=False)
    (dest/'map_conditional_method.txt').write_text(
        'Use saved multistart MAP modes from TP HMC initialization; no refitting.\n'
        'MAP density is defined in log kernel/noise parameters and eta=log(nu-2).\n'
        'W was marginalized when fitting these hyperparameters; this is not joint MAP in theta,W.\n'
        'IG convention: density proportional to W^(-a-1) exp(-b/W).\n'
        'Posterior shape=(nu+n)/2; scale=(nu-2+y^T C^-1 y)/2.\n'
        'Moments checked against SciPy; interval probabilities checked; MAP gradients checked.\n', encoding='utf-8')
    print(frame.to_string(index=False))


if __name__ == '__main__':
    main()
