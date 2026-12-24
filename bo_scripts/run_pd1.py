"""PD1 recorded-data BO, four inputs, eight models, MAP/NUTS/slice.

--steps is the total BO budget after five initial evaluations. No training.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from matern_bo import Model,ModelAcquisition,infer,MODELS,LABELS
from run_pilot import write_json
from run_model_comparison import clean
from diagnostic_plot import plot_regret,diagnostic_legend
from pd1_bo import load_table,select_candidate

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_DATA=ROOT/'bo_data/pd1/fashion_smpl_cnn_fashion_mnist_simple_cnn_simple_cnn_256'
METHODS=('map','nuts','slice')


def save_history(dest,state,physical,reference):
    best=np.minimum.accumulate(state['y'])
    with (dest/'observations.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['evaluation','bo_step','candidate_id','learning_rate','momentum','power',
                         'decay_steps_factor','error_rate','best_error_rate','table_simple_regret'])
        for i,(idx,y,b) in enumerate(zip(state['ids'],state['y'],best)):
            writer.writerow([i+1,max(0,i-4),idx,*physical[idx],y,b,b-reference])


def summarize(folder,config):
    rows=[];fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
    for ax,method in zip(axes,METHODS):
        for name in MODELS:
            cp=folder/name/method/'checkpoint.json'
            if not cp.exists():continue
            state=json.loads(cp.read_text());y=np.asarray(state['y'])
            regret=np.minimum.accumulate(y)[4:]-config['reference']['value']
            plot_regret(ax,regret,cp.parent,method,LABELS[name])
            rows.append(dict(model=name,method=method,completed_bo_steps=state['completed_steps'],
                best_error_rate=float(y.min()),best_candidate_id=state['ids'][int(y.argmin())],
                table_simple_regret=float(regret[-1]),
                inference_seconds=sum(t['inference_seconds'] for t in state['timings']),
                acquisition_seconds=sum(t['acquisition_seconds'] for t in state['timings'])))
        ax.set(title=method.upper(),xlabel='Completed BO steps');ax.grid(alpha=.2)
        if ax.lines:ax.legend(fontsize=7)
    axes[0].set_ylabel('Regret relative to best recorded candidate')
    fig.suptitle(f"PD1 / Matérn-5/2 / seed {config['seed']}\n{config['task']}",fontsize=10)
    diagnostic_legend(fig);fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)
    if rows:
        with (folder/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    p.add_argument('--output',type=Path,default=ROOT/'bo_figure/pd1_matern52_comparison')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=5)
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--warmup',type=int,default=256);p.add_argument('--samples',type=int,default=512)
    p.add_argument('--chains',type=int,default=2);p.add_argument('--map-starts',type=int,default=8)
    p.add_argument('--target-accept',type=float,default=.95);p.add_argument('--max-tree-depth',type=int,default=8)
    p.add_argument('--acquisition-draws',type=int,default=64);p.add_argument('--candidate-batch-size',type=int,default=256)
    args=p.parse_args()
    if (args.seed<0 or args.steps<0 or args.warmup<50 or args.samples<8 or args.chains<2
            or args.map_starts<2 or args.acquisition_draws<1 or args.candidate_batch_size<1
            or not 0<args.target_accept<1 or not 1<=args.max_tree_depth<=12):p.error('Invalid inference/budget settings')
    candidates,physical,outcomes,metadata=load_table(args.data)
    if args.steps+5>len(candidates):p.error('Budget exceeds available candidates')
    settings={k:getattr(args,k) for k in ('seed','warmup','samples','chains','map_starts','target_accept',
               'max_tree_depth','acquisition_draws','candidate_batch_size')}
    files=['bo_scripts/run_pd1.py','bo_scripts/pd1_bo.py','bo_scripts/matern_bo.py',
           'bo_scripts/multi_model_bo.py','bo_scripts/nuts_sampler.py','bo_scripts/gh_bo_core.py',
           'bo_scripts/run_pilot.py','bo_scripts/run_model_comparison.py','bo_scripts/beta_gp_bo.py',
           'GH_proc_joint_hmc.py','GP_TP_hmc.py','GH_proc_w_betaprior_hmc.py',
           'GH_proc_w_betaprior.py','GH_proc_w_betaprior_fit.py','GH_proc_w_betaprior_multid.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    folder=args.output/args.data.name/f'seed_{args.seed:03d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'experiment.json'
    if path.exists():
        config=json.loads(path.read_text())
        if (config['settings']!=settings or config['source_sha256']!=hashes
                or config['data']!=metadata):raise ValueError('Changed settings/source/data: use a new --output folder')
    else:
        ids=np.random.default_rng(args.seed).choice(len(candidates),5,replace=False)
        initial_y=outcomes[ids];scale=float(initial_y.std())
        config=dict(seed=args.seed,task=metadata['task'],dimension=4,settings=settings,source_sha256=hashes,
            data=metadata,initial_ids=ids.tolist(),initial_u=candidates[ids].tolist(),initial_y=initial_y.tolist(),
            output_center=float(initial_y.mean()),output_scale=scale if scale>1e-8 else 1.,
            scaling='Only initial outcomes; unit scale fallback if initial outcomes constant',
            models=list(MODELS),methods=list(METHODS),kernel='ARD Matern-5/2',
            lambda_fixed=1.,omega_fixed=1.,nu_fixed=5.,
            reference=dict(value=float(outcomes.min()),candidate_id=int(outcomes.argmin()),
                           used_only_for_scoring=True,scope='Best recorded candidate, not continuous optimum'),
            initial_design='Uniform sample of five unique recorded configurations, shared by all models/methods',
            acquisition='Latent EI over every unqueried candidate; chunked; at most acquisition_draws posterior draws',
            inference='Same priors and fixed-function MAP versus marginalized GP-function MCMC as Branin; four ARD weights per kernel',
            noise='Inferred likelihood noise; no extra noise added to recorded outcomes',
            resume='Total BO steps; deterministic per-update seeds; chain endpoints; repeat adaptation at each update')
        write_json(path,config)
    write_json(folder/'requested_budget.json',dict(steps=args.steps,models=args.models,methods=args.methods))
    for name in args.models:
        for method in args.methods:
            dest=folder/name/method;dest.mkdir(parents=True,exist_ok=True);cp=dest/'checkpoint.json'
            state=json.loads(cp.read_text()) if cp.exists() else dict(completed_steps=0,
                ids=config['initial_ids'].copy(),u=config['initial_u'].copy(),y=config['initial_y'].copy(),
                chain_endpoints=None,timings=[])
            ids=np.asarray(state['ids'])
            if (len(ids)!=5+state['completed_steps'] or len(set(ids))!=len(ids)
                    or np.any(ids<0) or np.any(ids>=len(candidates))):raise ValueError('Invalid checkpoint candidate IDs')
            np.testing.assert_array_equal(state['u'],candidates[ids]);np.testing.assert_array_equal(state['y'],outcomes[ids])
            for step in range(state['completed_steps']+1,args.steps+1):
                start=time.perf_counter()
                y=(np.asarray(state['y'])-config['output_center'])/config['output_scale']
                model=Model(state['u'],y,name)
                seed=args.seed*1000000+MODELS.index(name)*10000+step*100+METHODS.index(method)*10
                chains,diag,extra=infer(model,method,seed,state['chain_endpoints'],settings)
                fit_time=time.perf_counter()-start;pool=chains.reshape(-1,chains.shape[-1])
                draw_ids=np.random.default_rng(seed+50).choice(len(pool),min(args.acquisition_draws,len(pool)),replace=False)
                draws=pool[draw_ids];acq=ModelAcquisition(model,draws,method)
                idx,ei,remaining,values=select_candidate(acq,candidates,state['ids'],args.candidate_batch_size)
                acq_time=time.perf_counter()-start-fit_time
                stepdir=dest/f'step_{step:03d}';stepdir.mkdir(exist_ok=True)
                np.savez_compressed(stepdir/'inference.npz',sampling_chains=chains,physical_chains=model.physical(chains),
                    parameter_names=model.names,acquisition_draws=draws,train_ids=state['ids'],train_u=state['u'],train_y=state['y'],**extra)
                np.savez_compressed(stepdir/'acquisition.npz',candidate_ids=remaining,ei=values,selected_id=idx)
                write_json(stepdir/'diagnostics.json',clean(diag))
                timing=dict(step=step,inference_seed=seed,inference_seconds=fit_time,acquisition_seconds=acq_time,
                            candidate_id=idx,selected_u=candidates[idx].tolist(),observed_y=float(outcomes[idx]),ei_standardized=ei)
                write_json(stepdir/'selection.json',timing)
                state['ids'].append(idx);state['u'].append(candidates[idx].tolist());state['y'].append(float(outcomes[idx]))
                state['completed_steps']=step;state['chain_endpoints']=chains[:,-1,:].tolist();state['timings'].append(timing)
                write_json(cp,state);save_history(dest,state,physical,config['reference']['value'])
                fig,ax=plt.subplots(figsize=(7,3));ax.scatter(remaining,values,s=4)
                ax.scatter([idx],[ei],marker='*',s=80,color='red')
                ax.set(xlabel='Recorded candidate ID (not a spatial coordinate)',ylabel='EI (standardized)',title=f'{LABELS[name]} / {method} / step {step}')
                fig.tight_layout();fig.savefig(stepdir/'acquisition.png',dpi=130);plt.close(fig)
                print(f'{name}/{method} step {step}: best error={min(state["y"]):.6f}; fit {fit_time:.2f}s, EI {acq_time:.2f}s',flush=True)
                if method!='map':print('  diagnostics_ok:',diag['diagnostics_ok'],flush=True)
            summarize(folder,config)
    print('Results:',folder,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
