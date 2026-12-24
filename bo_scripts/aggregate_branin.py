"""Plot across-seed mean +/- sample SD of best-so-far Branin values.

No imputation or diagnostic-based filtering. Main comparison uses seeds
complete for every model/method; a second plot uses available cases per step.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from diagnostic_plot import step_status

LABELS={'ghp_const_beta':'GHP constant beta','ghp_beta_gp':'GHP varying beta',
        'ghp_mu_gp':'GHP GP mean','gp_mu_gp':'GP GP mean','stp_mu_gp':'STP GP mean',
        'gp_zero':'GP zero mean','stp_zero':'STP zero mean','ghp_zero':'GHP zero mean'}


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[1]/'bo_figure/branin_2d_matern52_nuts_comparison')
    parser.add_argument('--steps',type=int,default=10)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    folders=sorted(args.input.glob('seed_*'))
    configs={p:json.loads((p/'experiment.json').read_text()) for p in folders if (p/'experiment.json').exists()}
    if len(configs)<2:raise ValueError('Need at least two seeds')
    config=next(iter(configs.values()));models=config['models'];methods=config['methods']
    initial=len(config['initial_y']);reference=config['reference']['value']
    settings=lambda c:{k:v for k,v in c['settings'].items() if k!='seed'}
    for c in configs.values():
        if (settings(c)!=settings(config) or c['source_sha256']!=config['source_sha256']
                or c['models']!=models or c['methods']!=methods or len(c['initial_y'])!=initial
                or c['kernel']!=config['kernel'] or c['reference']!=config['reference']):
            raise ValueError('Seeds have incompatible experiment configurations')
    data={};coverage=[];complete=[]
    for folder,c in configs.items():
        full=True
        for model in models:
            for method in methods:
                dest=folder/model/method;cp=dest/'checkpoint.json'
                state=json.loads(cp.read_text()) if cp.exists() else None
                steps=state['completed_steps'] if state else -1
                coverage.append(dict(seed=c['seed'],model=model,method=method,
                                     completed_bo_steps=steps if state else '',checkpoint_present=state is not None))
                if steps<args.steps:full=False
                if state:
                    y=np.asarray(state['y'],dtype=float)
                    if len(y)!=initial+steps or not np.isfinite(y).all():raise ValueError(f'Invalid checkpoint: {cp}')
                    np.testing.assert_array_equal(y[:initial],c['initial_y'])
                    best=np.minimum.accumulate(y)[initial-1:]
                    statuses=[None]+[step_status(dest,method,j) for j in range(1,steps+1)]
                    data[(c['seed'],model,method)]=(best,statuses)
        if full:complete.append(c['seed'])
    output=args.input/'aggregate';output.mkdir(exist_ok=True)
    write_csv(output/'coverage.csv',coverage)
    if len(complete)<2:raise ValueError('Fewer than two fully complete seeds; see coverage.csv')
    all_seeds=[c['seed'] for c in configs.values()]
    records=[]
    for cohort,seeds in [('balanced',complete),('available',all_seeds)]:
        for model in models:
            for method in methods:
                for step in range(args.steps+1):
                    values=[];statuses=[];used=[]
                    for seed in seeds:
                        item=data.get((seed,model,method))
                        if item is not None and len(item[0])>step:
                            values.append(item[0][step]);statuses.append(item[1][step]);used.append(seed)
                    records.append(dict(cohort=cohort,model=model,method=method,bo_step=step,
                        function_evaluations=initial+step,n_seeds=len(values),
                        mean_best_y=float(np.mean(values)) if values else None,
                        std_best_y=float(np.std(values,ddof=1)) if len(values)>1 else None,
                        mean_simple_regret=float(np.mean(values)-reference) if values else None,
                        diagnostic_pass=sum(s is True for s in statuses),diagnostic_fail=sum(s is False for s in statuses),
                        diagnostic_unavailable=sum(s is None for s in statuses),seed_ids=' '.join(map(str,used))))
    write_csv(output/'mean_std.csv',records)
    def series(cohort,model,method):
        rows=[r for r in records if r['cohort']==cohort and r['model']==model and r['method']==method]
        return [np.array([r[k] for r in rows],dtype=float) for k in ('function_evaluations','mean_best_y','std_best_y')]
    def save(fig,name):
        fig.savefig(output/(name+'.png'),dpi=200)
        fig.savefig(output/(name+'.pdf'))
        plt.close(fig)
    for cohort in ('balanced','available'):
        fig,axes=plt.subplots(1,len(methods),figsize=(17,5),sharey=True,squeeze=False)
        for ax,method in zip(axes[0],methods):
            for model in models:
                x,mean,sd=series(cohort,model,method)
                ax.errorbar(x,mean,yerr=sd,label=LABELS[model],marker='o',markersize=3,
                            linewidth=1.4,elinewidth=.7,capsize=2,alpha=.85)
            ax.axhline(reference,color='black',linestyle=':',linewidth=.8)
            ax.set(title=method.upper(),xlabel=f'Function evaluations ({initial} initial points)')
            ax.grid(alpha=.2)
        axes[0,0].set_ylabel('Best observed Branin value (lower is better)')
        title=(f'Same {len(complete)} complete seeds for every curve' if cohort=='balanced'
               else f'Available cases from {len(all_seeds)} seeds; n varies by curve/step (see CSV)')
        fig.suptitle('Branin 2D / Matérn-5/2 — '+title+'\nMean ± 1 sample standard deviation; failed diagnostics retained',fontsize=12)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=9,frameon=False)
        fig.tight_layout(rect=(0,.13,1,.93));save(fig,cohort+'_mean_std')
    # Easier-to-read companion: compare inference methods within each model.
    fig,axes=plt.subplots(2,4,figsize=(16,8),sharex=True,sharey=True)
    for ax,model in zip(axes.flat,models):
        for method in methods:
            x,mean,sd=series('balanced',model,method)
            line,=ax.plot(x,mean,'o-',markersize=3,label=method.upper())
            ax.fill_between(x,mean-sd,mean+sd,color=line.get_color(),alpha=.12)
        ax.axhline(reference,color='black',linestyle=':',linewidth=.7)
        ax.set_title(LABELS[model],fontsize=11);ax.grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel('Function evaluations')
    for ax in axes[:,0]:ax.set_ylabel('Best observed Branin value')
    fig.suptitle(f'Branin / Matérn-5/2 — {len(complete)} complete seeds; mean ± 1 sample SD')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.05,1,.95));save(fig,'balanced_by_model')
    metadata=dict(balanced_seed_ids=complete,available_seed_ids=all_seeds,
                  excluded_from_balanced=[s for s in all_seeds if s not in complete],
                  total_bo_steps=args.steps,initial_evaluations=initial,
                  statistic='Across-seed mean and sample SD (ddof=1) of cumulative minimum in original objective units',
                  uncertainty='SD, not standard error or confidence interval; bars are not clipped at the global minimum',
                  missing_data='No forward filling; available-case counts recorded at every step',
                  diagnostics='All runs retained regardless of diagnostics; pass/fail counts in mean_std.csv',
                  source_sha256=config['source_sha256'])
    (output/'aggregation.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2));print('Saved plots and tables to',output)


if __name__=='__main__':main()
