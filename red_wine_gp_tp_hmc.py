"""Five red-wine 360/40 comparisons: collapsed GP/TP HMC, learned nu.

One ARD SE plus diagonal noise; zero mean after training-only centering.
This is a documented comparison, not an exact reproduction of unspecified
paper priors, preprocessing, seeds, or HMC settings.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats
from scipy.spatial.distance import pdist, squareform, cdist
from threadpoolctl import threadpool_limits
from GH_proc_w_betaprior_hmc import sample_hmc, chain_diagnostics
from shared_beta_plugin_experiment import write_json
from GH_zero_tabular_bayes import mixture_logpdf, mixture_quantile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figure/red_wine_gp_tp_hmc_five_splits'
SOURCE=ROOT.parent/'data/winequality/winequality-red.csv'
SEEDS=(27027,27028,27029,27030,27031)


class Posterior:
    def __init__(self,x,y,model):
        self.x,self.y,self.model=x,y,model
        self.n,self.d=x.shape
        self.dist=np.stack([pdist(x[:,j:j+1],'sqeuclidean') for j in range(self.d)])
        self.center=np.r_[np.log([1.,.1]),np.full(self.d,np.log(1/self.d))]
        self.sd=np.full(self.d+2,2.)
        if model=='tp':
            self.center=np.r_[self.center,np.log(3.)];self.sd=np.r_[self.sd,1.]
        self.dim=len(self.center)
        self.diag=np.diag_indices(self.n)

    def evaluate(self,q,gradient=True):
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                v,k=np.exp(q[:2]);w=np.exp(q[2:2+self.d])
                K=squareform(v*np.exp(-.5*(w@self.dist)));K[self.diag]=v
                A=K.copy();A[self.diag]+=k
                L=linalg.cholesky(A,lower=True,check_finite=False)
                alpha=linalg.cho_solve((L,True),self.y,check_finite=False)
                b=float(self.y@alpha);ld=np.log(L.diagonal()).sum()
                if self.model=='gp':
                    ll=-.5*self.n*np.log(2*np.pi)-ld-.5*b;coef=1.;nu=np.inf
                else:
                    nu=2+np.exp(q[-1]);r=nu-2
                    ll=special.gammaln((nu+self.n)/2)-special.gammaln(nu/2)-.5*self.n*np.log(np.pi*r)-ld-.5*(nu+self.n)*np.log1p(b/r)
                    coef=(nu+self.n)/(r+b)
                z=(q-self.center)/self.sd
                logp=ll-.5*z@z-np.log(self.sd*np.sqrt(2*np.pi)).sum()
                if not gradient:return dict(logp=logp,ll=ll,L=L,alpha=alpha,b=b,nu=nu)
                lower,info=linalg.lapack.dpotri(L,lower=1)
                if info:raise np.linalg.LinAlgError('POTRI')
                inv=lower+lower.T;inv[self.diag]*=.5
                score=.5*(coef*np.outer(alpha,alpha)-inv);weighted=score*K
                g=np.r_[weighted.sum(),k*np.trace(score),-.5*w*(self.dist@(2*squareform(weighted,checks=False)))]
                if self.model=='tp':
                    dn=.5*special.digamma((nu+self.n)/2)-.5*special.digamma(nu/2)-.5*self.n/r-.5*np.log1p(b/r)+.5*(nu+self.n)*b/(r*(r+b))
                    g=np.r_[g,dn*r]
                return float(logp),g-z/self.sd
        except (FloatingPointError,OverflowError,np.linalg.LinAlgError):
            if gradient:return -np.inf,np.zeros(self.dim)
            raise

    def predict(self,q,xp):
        p=self.evaluate(q,False);v,k=np.exp(q[:2]);w=np.exp(q[2:2+self.d])
        B=v*np.exp(-.5*cdist(self.x*np.sqrt(w),xp*np.sqrt(w),'sqeuclidean'))
        solved=linalg.solve_triangular(p['L'],B,lower=True,check_finite=False)
        C=v*np.exp(-.5*cdist(xp*np.sqrt(w),xp*np.sqrt(w),'sqeuclidean'))+k*np.eye(len(xp))-solved.T@solved
        C=(C+C.T)/2
        factor=1 if self.model=='gp' else (p['nu']-2+p['b'])/(p['nu']+self.n)
        return B.T@p['alpha'],factor*C,p['nu']+self.n


def prepare(seed):
    frame=pd.read_csv(SOURCE,sep=';').drop_duplicates()
    indices=np.sort(np.random.default_rng(seed).choice(len(frame),400,replace=False))
    subset=frame.iloc[indices];x=subset.drop(columns='quality').to_numpy();y=subset.quality.to_numpy(float)
    _,groups=np.unique(x,axis=0,return_inverse=True)
    train=[]
    for group in np.random.default_rng(seed+100000).permutation(np.unique(groups)):
        ids=np.flatnonzero(groups==group)
        if len(train)+len(ids)<=360:train.extend(ids)
        if len(train)==360:break
    train=np.sort(train);test=np.setdiff1d(np.arange(400),train)
    assert len(train)==360 and len(test)==40 and not np.intersect1d(groups[train],groups[test]).size
    xm=x[train].mean(0);xs=x[train].std(0);ym=y[train].mean();ys=y[train].std()
    data=dict(x=x,y=y,train=train,test=test,x_scaled=(x-xm)/xs,y_scaled=(y-ym)/ys,
              x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys,source_rows=subset.index.to_numpy())
    folder=OUT/f'split_{seed}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'dataset.npz'
    if path.exists():
        with np.load(path) as old:
            for key in data:np.testing.assert_array_equal(old[key],data[key])
    else:np.savez_compressed(path,**data)
    return data,folder


def initialize(target,folder,seed):
    path=folder/'initialization.json'
    if path.exists():return json.loads(path.read_text())
    rng=np.random.default_rng(seed);modes=[]
    for i in range(8):
        start=target.center+(rng.normal(0,.7,target.dim) if i else 0)
        def objective(q):
            p,g=target.evaluate(q);return -p,-g
        fit=optimize.minimize(objective,start,jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-12,gtol=1e-6))
        modes.append(dict(q=fit.x,logp=-fit.fun))
    best=max(modes,key=lambda a:a['logp']);q=np.array(best['q'])
    eps=1e-4;eye=np.eye(target.dim)
    H=np.column_stack([(target.evaluate(q+eps*e)[1]-target.evaluate(q-eps*e)[1])/(2*eps) for e in eye])
    values,vectors=np.linalg.eigh(-.5*(H+H.T))
    transform=vectors@np.diag(1/np.sqrt(np.maximum(values,.1)))
    # Independent finite differences check all coordinates including log(nu-2).
    numeric=np.array([(target.evaluate(q+eps*e)[0]-target.evaluate(q-eps*e)[0])/(2*eps) for e in eye])
    np.testing.assert_allclose(target.evaluate(q)[1],numeric,atol=2e-5,rtol=2e-5)
    p=target.evaluate(q,False)
    v,k=np.exp(q[:2]);w=np.exp(q[2:2+target.d])
    C=v*np.exp(-.5*cdist(target.x*np.sqrt(w),target.x*np.sqrt(w),'sqeuclidean'))+k*np.eye(target.n)
    reference=(target.reference_logpdf(q) if hasattr(target,'reference_logpdf') else
               stats.multivariate_normal.logpdf(target.y,cov=C) if target.model=='gp' else
               stats.multivariate_t.logpdf(target.y,shape=C*(p['nu']-2)/p['nu'],df=p['nu']))
    np.testing.assert_allclose(p['ll'],reference,atol=1e-7)
    record=dict(mode=q,transform=transform,modes=modes,max_gradient_error=float(max(abs(numeric-target.evaluate(q)[1]))),scipy_logpdf_checked=True)
    write_json(path,record);return record


def sample(target,folder,seed):
    init=initialize(target,folder,seed);mode=np.asarray(init['mode']);T=np.asarray(init['transform'])
    def whitened(z):
        p,g=target.evaluate(mode+T@z);return p,T.T@g
    rng=np.random.default_rng(seed)
    starts=np.stack([linalg.solve(T,np.asarray(m['q'])-mode) for m in sorted(init['modes'],key=lambda a:-a['logp'])[:4]])+rng.normal(0,.4,(4,target.dim))
    for attempt in range(3):
        path=folder/f'attempt_{attempt+1}.npz'
        if path.exists():
            with np.load(path) as d:fit={k:d[k] for k in d.files}
        else:
            settings=dict(warmup=600*(attempt+1),draws=1200*2**attempt,seed=seed+attempt*1000,
                          leapfrog_steps=(5,12),target_accept=(.9,.97,.99)[attempt],step_size=.1,verbose=True,
                          chain_workers=getattr(target,'chain_workers',2))
            write_json(folder/f'attempt_{attempt+1}_settings.json',settings)
            fit=sample_hmc(whitened,starts,**settings)
            np.savez_compressed(path,**{k:v for k,v in fit.items() if isinstance(v,np.ndarray)})
        q=mode+fit['samples']@T.T
        diag=chain_diagnostics(q)
        report=dict(max_rhat=float(max(diag['rhat'])),min_bulk_ess=float(min(diag['ess_bulk'])),
                    min_tail_ess=float(min(diag['ess_tail'])),divergences=int(fit['divergent'].sum()),
                    acceptance=float(fit['acceptance'].mean()),attempt=attempt+1,chains=4,draws_per_chain=q.shape[1])
        report['passed']=report['max_rhat']<1.01 and min(report['min_bulk_ess'],report['min_tail_ess'])>400 and report['divergences']==0
        write_json(folder/'sampling_report.json',report)
        print(target.model,seed,report,flush=True)
        if report['passed']:
            np.savez_compressed(folder/'posterior.npz',samples=q,**diag)
            return q,report
        starts=fit['samples'][:,-1]
    raise RuntimeError(f'Unconverged HMC: {folder}; retained attempts for investigation')


def predict(target,data,samples,folder):
    xp=data['x_scaled'][data['test']];truth=data['y'][data['test']]
    means=[];scales=[];dfs=[];joint=[]
    for i,q in enumerate(samples.reshape(-1,target.dim)):
        mean,C,df=target.predict(q,xp);mean=data['y_mean']+data['y_scale']*mean;C=C*data['y_scale']**2
        means.append(mean);scales.append(np.sqrt(np.diag(C)));dfs.append(df)
        joint.append(stats.multivariate_normal.logpdf(truth,mean=mean,cov=C) if target.model=='gp' else
                     stats.multivariate_t.logpdf(truth,loc=mean,shape=C,df=df))
        if i%1000==0:print(f'{target.model} predictive draws {i}/{samples.shape[0]*samples.shape[1]}',flush=True)
    means=np.array(means);scales=np.array(scales);weights=np.full(len(means),1/len(means))
    df=None if target.model=='gp' else np.array(dfs)[:,None]
    lp=mixture_logpdf(truth,means,scales,weights,df)
    ci=np.stack([mixture_quantile(p,means,scales,weights,df) for p in (.025,.975)],axis=1)
    mean=means.mean(0);variance=np.mean(scales**2*(1 if df is None else df/(df-2))+(means-mean)**2,axis=0)
    joint_logp=float(special.logsumexp(joint)-np.log(len(joint)))
    # Chain-to-chain predictive-score variability flags Monte Carlo sensitivity.
    bychain=[];n=samples.shape[1]
    for c in range(4):
        sl=slice(c*n,(c+1)*n);w=np.full(n,1/n)
        bychain.append(dict(pointwise_nlpd=float(-mixture_logpdf(truth,means[sl],scales[sl],w,None if df is None else df[sl]).mean()),
                            joint_log_predictive=float(special.logsumexp(np.array(joint)[sl])-np.log(n))))
    scores=dict(model=target.model,n_train=360,n_test=40,mse=float(np.mean((truth-mean)**2)),
        rmse=float(np.sqrt(np.mean((truth-mean)**2))),pointwise_nlpd=float(-lp.mean()),
        joint_log_predictive=joint_logp,joint_nlpd_per_point=-joint_logp/40,
        coverage_95=float(np.mean((truth>=ci[:,0])&(truth<=ci[:,1]))),interval_width=float(np.mean(ci[:,1]-ci[:,0])),
        chain_scores=bychain)
    np.savez_compressed(folder/'predictions.npz',mean=mean,variance=variance,ci=ci,pointwise_logpdf=lp,truth=truth)
    write_json(folder/'scores.json',scores)
    physical=np.exp(samples.reshape(-1,target.dim));
    if target.model=='tp':physical[:,-1]+=2
    names=['variance','noise']+[f'inverse_length_squared_{i+1}' for i in range(target.d)]+(['nu'] if target.model=='tp' else [])
    names=getattr(target,'parameter_names',names)
    pd.DataFrame(dict(parameter=names,mean=physical.mean(0),sd=physical.std(0,ddof=1),q025=np.quantile(physical,.025,axis=0),q975=np.quantile(physical,.975,axis=0))).to_csv(folder/'parameters.csv',index=False)
    return scores


def summarize():
    rows=[]
    for seed in SEEDS:
        for model in ('gp','tp'):
            path=OUT/f'split_{seed}'/model/'scores.json'
            if path.exists():
                r=json.loads(path.read_text());r.pop('chain_scores');rows.append(dict(seed=seed,**r))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'per_split_scores.csv',index=False)
    if len(frame)!=10:return
    metrics=['rmse','mse','pointwise_nlpd','joint_log_predictive','joint_nlpd_per_point','coverage_95','interval_width']
    summary=frame.groupby('model')[metrics].agg(['mean','std']);summary.to_csv(OUT/'scores.csv')
    paired=frame[frame.model=='tp'].set_index('seed')[metrics]-frame[frame.model=='gp'].set_index('seed')[metrics]
    paired.to_csv(OUT/'paired_tp_minus_gp.csv')
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Red-wine regression: mean $\pm$ sample SD across five random 400-row subsets, each split into 360 training and 40 test observations. One ARD SE plus noise, matched zero mean after training-only centering, HMC hyperparameters; TP learns $\nu$. Exact duplicates removed.}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & RMSE & MSE & Pointwise NLPD & Joint log predictive & Coverage (\%) \\',r'\midrule']
    for model in ('gp','tp'):
        cells=[model.upper()]
        for metric in metrics[:4]+['coverage_95']:
            scale=100 if metric=='coverage_95' else 1
            cells.append(f'${scale*summary.loc[model,(metric,"mean")]:.4f} \\pm {scale*summary.loc[model,(metric,"std")]:.4f}$')
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/'comparison.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT/'regression.pdf') as pdf:
        for seed in SEEDS:
            fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
            for ax,model in zip(axes,('gp','tp')):
                with np.load(OUT/f'split_{seed}'/model/'predictions.npz') as p:
                    ax.errorbar(p['truth'],p['mean'],yerr=np.maximum(0,np.stack([p['mean']-p['ci'][:,0],p['ci'][:,1]-p['mean']])),fmt='o',ms=3,alpha=.65)
                    bounds=[min(p['truth'].min(),p['ci'].min()),max(p['truth'].max(),p['ci'].max())]
                    ax.plot(bounds,bounds,'k--',lw=1)
                    ax.set(title=model.upper(),xlabel='Observed quality',ylabel='Predicted quality (95% interval)')
            fig.suptitle(f'Red wine: split {seed}, 360 training / 40 test')
            fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    diagnostic_rows=[]
    mc_rows=[]
    for seed in SEEDS:
        for model in ('gp','tp'):
            report=json.loads((OUT/f'split_{seed}'/model/'sampling_report.json').read_text())
            assert report['passed']
            diagnostic_rows.append(dict(seed=seed,model=model,**report))
            scores=json.loads((OUT/f'split_{seed}'/model/'scores.json').read_text())
            mc_rows.append(dict(seed=seed,model=model,
                pointwise_nlpd_chain_sd=float(np.std([c['pointwise_nlpd'] for c in scores['chain_scores']],ddof=1)),
                joint_log_predictive_chain_sd=float(np.std([c['joint_log_predictive'] for c in scores['chain_scores']],ddof=1))))
    pd.DataFrame(diagnostic_rows).to_csv(OUT/'sampling_diagnostics.csv',index=False)
    pd.DataFrame(mc_rows).to_csv(OUT/'predictive_chain_variability.csv',index=False)
    write_json(OUT/'validation.json',dict(passed=True,n_fits=10,
        checks=['Source and deterministic subsets reproduced on resume','Disjoint identical-X training/test groups',
                'Training-only scaling','Finite-difference gradients including log(nu-2)',
                'Training likelihood matches SciPy multivariate distributions',
                'Small-data joint-to-conditional density identity tested independently',
                'Four-chain Rhat<1.01, bulk and tail ESS>400, zero retained divergences'],
        predictive_draws='All retained draws, no thinning; analytic Normal/Student-t component densities.'))
    print(summary.to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--model',choices=['gp','tp']);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'experiment.json',dict(source=str(SOURCE),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),seeds=SEEDS,
        data='Red wine; exact duplicates removed, uniformly sample400, split whole identical-X groups360/40.',
        preprocessing='Training-only standardization of11inputs and target; zero mean on standardized target.',
        priors='Independent normal on log variance, log noise, log inverse squared ARD lengths: means log(1),log(.1),log(1/11); SD2. TP log(nu-2)~Normal(log3,1).',
        W='Analytically integrated IG(nu/2,(nu-2)/2); same W scales latent kernel and noise.',
        inference='Four-chain HMC on log hyperparameters, affine Hessian preconditioning. No extra Jacobian for priors defined on logs; affine Jacobian constant.',
        evaluation='Original quality units; average pointwise negative log predictive density and joint40dimensional log predictive density; integrate all retained hyperparameter draws via logsumexp.',
        caveat='Not an exact paper reproduction: preprocessing, priors, mean treatment, nu inference and seeds are explicit choices. Splits may overlap; sample SD is descriptive.'))
    for seed in ([args.seed] if args.seed else SEEDS):
        data,root=prepare(seed)
        for model in ([args.model] if args.model else ('gp','tp')):
            folder=root/model;folder.mkdir(exist_ok=True)
            if (folder/'scores.json').exists():continue
            target=Posterior(data['x_scaled'][data['train']],data['y_scaled'][data['train']],model)
            samples,report=sample(target,folder,seed+(0 if model=='gp' else 100))
            predict(target,data,samples,folder)
            summarize()
    summarize()


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
