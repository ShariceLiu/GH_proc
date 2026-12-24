"""Matched zero-mean GHP on the five saved red-wine splits; fixed GIG(1,1,1)."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import linalg, special, stats, integrate
from scipy.spatial.distance import squareform, cdist
import red_wine_gp_tp_hmc as base
from GH_fixed_function import log_scaled_bessel_k, gig_moments
from shared_beta_plugin_experiment import write_json
from threadpoolctl import threadpool_limits

OUT=base.ROOT/'figure/red_wine_ghp_zero_hmc_five_splits'


def log_z(p,chi,psi):
    radius=np.sqrt(chi*psi)
    return np.log(2.)+.5*p*np.log(chi/psi)+log_scaled_bessel_k(p,radius)-radius


def gh_logpdf(delta,C,p,chi,psi):
    L=linalg.cholesky(C,lower=True)
    z=linalg.solve_triangular(L,delta,lower=True)
    n=len(delta)
    return -.5*n*np.log(2*np.pi)-np.log(L.diagonal()).sum()+log_z(p-n/2,chi+z@z,psi)-log_z(p,chi,psi)


class Posterior(base.Posterior):
    def __init__(self,x,y):
        super().__init__(x,y,'gp')
        self.model='ghp_zero'

    def evaluate(self,q,gradient=True):
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                v,k=np.exp(q[:2]);w=np.exp(q[2:])
                K=squareform(v*np.exp(-.5*(w@self.dist)));K[self.diag]=v
                A=K.copy();A[self.diag]+=k
                L=linalg.cholesky(A,lower=True,check_finite=False)
                alpha=linalg.cho_solve((L,True),self.y,check_finite=False)
                b=float(self.y@alpha);p=1-self.n/2;chi=1+b
                ll=-.5*self.n*np.log(2*np.pi)-np.log(L.diagonal()).sum()+log_z(p,chi,1.)-log_z(1.,1.,1.)
                z=(q-self.center)/self.sd
                lp=ll-.5*z@z-np.log(self.sd*np.sqrt(2*np.pi)).sum()
                if not gradient:return dict(logp=lp,ll=ll,L=L,alpha=alpha,b=b,p=p,chi=chi)
                invlow,info=linalg.lapack.dpotri(L,lower=1)
                if info:raise np.linalg.LinAlgError('POTRI')
                inv=invlow+invlow.T;inv[self.diag]*=.5
                # Fisher identity: the Gaussian covariance score averaged over W.
                coef=np.exp(log_scaled_bessel_k(p-1,np.sqrt(chi))-log_scaled_bessel_k(p,np.sqrt(chi)))/np.sqrt(chi)
                weighted=.5*(coef*np.outer(alpha,alpha)-inv)*K
                score=.5*(coef*np.outer(alpha,alpha)-inv)
                g=np.r_[weighted.sum(),k*np.trace(score),-.5*w*(self.dist@(2*squareform(weighted,checks=False)))]
                return float(lp),g-z/self.sd
        except (FloatingPointError,OverflowError,np.linalg.LinAlgError):
            if gradient:return -np.inf,np.zeros(self.dim)
            raise

    def reference_logpdf(self,q):
        p=self.evaluate(q,False);n=self.n
        mode=np.log(np.sqrt(p['chi']))+np.arcsinh(p['p']/np.sqrt(p['chi']))
        def kernel(t):return p['p']*t-.5*(p['chi']*np.exp(-t)+np.exp(t))
        top=kernel(mode)
        integral=integrate.quad(lambda t:np.exp(kernel(t)-top),mode-8,mode+8,epsabs=1e-12,epsrel=1e-12)[0]
        return -.5*n*np.log(2*np.pi)-np.log(p['L'].diagonal()).sum()+top+np.log(integral)-log_z(1.,1.,1.)

    def conditional(self,q,xp):
        p=self.evaluate(q,False);v,k=np.exp(q[:2]);w=np.exp(q[2:])
        B=v*np.exp(-.5*cdist(self.x*np.sqrt(w),xp*np.sqrt(w),'sqeuclidean'))
        solved=linalg.solve_triangular(p['L'],B,lower=True,check_finite=False)
        C=v*np.exp(-.5*cdist(xp*np.sqrt(w),xp*np.sqrt(w),'sqeuclidean'))+k*np.eye(len(xp))-solved.T@solved
        return B.T@p['alpha'],.5*(C+C.T),p


def w_rule(p,chi,count):
    """Gauss-Hermite integration in log W, normalized per posterior draw."""
    nodes,weights=special.roots_hermite(count)
    chi=np.asarray(chi)
    center=.5*np.log(chi)+np.arcsinh(p/np.sqrt(chi))
    curvature=np.sqrt(p*p+chi)
    t=center[:,None]+np.sqrt(2/curvature[:,None])*nodes
    mass=p*t-.5*(chi[:,None]*np.exp(-t)+np.exp(t))+nodes**2+np.log(weights)
    mass-=special.logsumexp(mass,axis=1)[:,None]
    return np.exp(t),mass


def predict(target,data,samples,folder):
    flat=samples.reshape(-1,target.dim);xp=data['x_scaled'][data['test']]
    truth=data['y'][data['test']];scale=float(data['y_scale']);means=[];variances=[];chis=[];ew=[];vw=[];joint=[];logpdf=[]
    p=1-target.n/2
    for i,q in enumerate(flat):
        mean,C,info=target.conditional(q,xp)
        mean=data['y_mean']+scale*mean;C=C*scale**2;chi=info['chi'];d=truth-mean
        m,var=gig_moments(p,chi,1.)
        logpdf.append(-.5*np.log(2*np.pi*np.diag(C))+log_z(p-.5,chi+d*d/np.diag(C),1.)-log_z(p,chi,1.))
        joint.append(gh_logpdf(d,C,p,chi,1.))
        means.append(mean);variances.append(np.diag(C));chis.append(chi);ew.append(m);vw.append(var)
        if i%1000==0:print('prediction',i,'/',len(flat),flush=True)
    means,variances,chis,ew,vw,logpdf,joint=map(np.asarray,(means,variances,chis,ew,vw,logpdf,joint))
    W,lw=w_rule(p,chis,32);weights=np.exp(lw)
    np.testing.assert_allclose(np.sum(weights*W,axis=1),ew,rtol=1e-8)
    np.testing.assert_allclose(np.sum(weights*(W-ew[:,None])**2,axis=1),vw,rtol=1e-7)
    def cdf(values,nodes=W,weights=weights):
        result=np.zeros(len(truth))
        for j in range(nodes.shape[1]):
            result+=np.sum(weights[:,j,None]*special.ndtr((values-means)/np.sqrt(nodes[:,j,None]*variances)),axis=0)/len(flat)
        return result
    mean=means.mean(0);variance=np.mean(ew[:,None]*variances+(means-mean)**2,axis=0)
    endpoints=[]
    for probability in (.025,.975):
        lo=mean-12*np.sqrt(variance);hi=mean+12*np.sqrt(variance)
        assert (cdf(lo)<probability).all() and (cdf(hi)>probability).all()
        for _ in range(45):
            mid=(lo+hi)/2;below=cdf(mid)<probability
            lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
        endpoints.append((lo+hi)/2)
    ci=np.column_stack(endpoints)
    W64,lw64=w_rule(p,chis,64)
    for j,prob in enumerate((.025,.975)):
        np.testing.assert_allclose(cdf(ci[:,j],W64,np.exp(lw64)),prob,atol=1e-8)
    lp=special.logsumexp(logpdf,axis=0)-np.log(len(flat));jl=float(special.logsumexp(joint)-np.log(len(flat)))
    chain_scores=[];n=samples.shape[1]
    for c in range(4):
        sl=slice(c*n,(c+1)*n)
        chain_scores.append(dict(pointwise_nlpd=float(-(special.logsumexp(logpdf[sl],axis=0)-np.log(n)).mean()),
            joint_log_predictive=float(special.logsumexp(joint[sl])-np.log(n))))
    scores=dict(model='ghp_zero',n_train=target.n,n_test=len(truth),mse=float(np.mean((truth-mean)**2)),
        rmse=float(np.sqrt(np.mean((truth-mean)**2))),pointwise_nlpd=float(-lp.mean()),joint_log_predictive=jl,
        joint_nlpd_per_point=-jl/len(truth),coverage_95=float(np.mean((truth>=ci[:,0])&(truth<=ci[:,1]))),
        interval_width=float(np.mean(ci[:,1]-ci[:,0])),chain_scores=chain_scores)
    np.savez_compressed(folder/'predictions.npz',mean=mean,variance=variance,ci=ci,truth=truth,pointwise_logpdf=lp)
    np.savez_compressed(folder/'W_components.npz',chi=chis,p=p,psi=1.)
    write_json(folder/'W_posterior.json',dict(mean=float(ew.mean()),sd=float(np.sqrt(vw.mean()+ew.var())),
        mean_conditional_sd=float(np.sqrt(vw).mean()),mean_conditional_cv=float((np.sqrt(vw)/ew).mean())))
    physical=np.exp(flat);names=['variance','noise']+[f'inverse_length_squared_{i+1}' for i in range(target.d)]
    pd.DataFrame(dict(parameter=names,mean=physical.mean(0),sd=physical.std(0,ddof=1),
        q025=np.quantile(physical,.025,axis=0),q975=np.quantile(physical,.975,axis=0))).to_csv(folder/'parameters.csv',index=False)
    write_json(folder/'scores.json',scores)
    return scores


def summarize():
    rows=[];diagnostics=[];chain_variability=[]
    for seed in base.SEEDS:
        for model in ('gp','tp','ghp_zero'):
            folder=(OUT if model=='ghp_zero' else base.OUT)/f'split_{seed}'/model
            if not (folder/'scores.json').exists():return
            row=json.loads((folder/'scores.json').read_text());chains=row.pop('chain_scores')
            chain_variability.append(dict(seed=seed,model=model,
                pointwise_nlpd_chain_sd=float(np.std([c['pointwise_nlpd'] for c in chains],ddof=1)),
                joint_log_predictive_chain_sd=float(np.std([c['joint_log_predictive'] for c in chains],ddof=1))))
            rows.append(dict(seed=seed,**row))
            diagnostics.append(dict(seed=seed,model=model,**json.loads((folder/'sampling_report.json').read_text())))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'per_split_scores.csv',index=False)
    metrics=['mse','rmse','pointwise_nlpd','joint_log_predictive','coverage_95','interval_width']
    summary=frame.groupby('model')[metrics].agg(['mean','std']);summary.to_csv(OUT/'scores.csv')
    pd.DataFrame(diagnostics).to_csv(OUT/'sampling_diagnostics.csv',index=False)
    pd.DataFrame(chain_variability).to_csv(OUT/'predictive_chain_variability.csv',index=False)
    paired=frame[frame.model=='ghp_zero'].set_index('seed')[metrics]-frame[frame.model=='gp'].set_index('seed')[metrics]
    paired.to_csv(OUT/'paired_ghp_minus_gp.csv')
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Red wine, five identical 360/40 splits. HMC hyperparameters; zero mean in standardized coordinates; one ARD SE plus noise. TP learns $\nu$; GHP fixes $\lambda=\omega=1$, $\beta=0$. Original-unit scores, mean $\pm$ sample SD.}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & MSE & RMSE & NLPD & Joint log predictive & Coverage (\%) \\',r'\midrule']
    for model in ('gp','tp','ghp_zero'):
        cells=[model.upper().replace('_',r'\_')]
        for metric in metrics[:5]:
            s=100 if metric=='coverage_95' else 1
            cells.append(f'${s*summary.loc[model,(metric,"mean")]:.4f} \\pm {s*summary.loc[model,(metric,"std")]:.4f}$')
        lines.append(' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (OUT/'comparison.tex').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT/'regression.pdf') as pdf:
        for seed in base.SEEDS:
            fig,axes=plt.subplots(1,3,figsize=(13,4),sharex=True,sharey=True)
            for ax,model in zip(axes,('gp','tp','ghp_zero')):
                folder=(OUT if model=='ghp_zero' else base.OUT)/f'split_{seed}'/model
                with np.load(folder/'predictions.npz') as z:
                    ax.vlines(z['truth'],z['ci'][:,0],z['ci'][:,1],alpha=.4)
                    ax.scatter(z['truth'],z['mean'],s=12)
                    low=min(z['truth'].min(),z['ci'].min());high=max(z['truth'].max(),z['ci'].max())
                    ax.plot([low,high],[low,high],'k--',lw=.8)
                    ax.set(title=model.upper(),xlabel='Observed quality',ylabel='Predictive mean and 95% interval')
                    row=frame[(frame.seed==seed)&(frame.model==model)].iloc[0]
                    np.testing.assert_allclose(np.mean((z['truth']-z['mean'])**2),row.mse,atol=1e-12)
                    np.testing.assert_allclose(-z['pointwise_logpdf'].mean(),row.pointwise_nlpd,atol=1e-12)
                    assert np.isfinite(z['variance']).all() and (z['variance']>0).all()
            fig.suptitle(f'Red wine, split {seed}: 360 training / 40 test')
            fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    assert all(d['passed'] for d in diagnostics)
    write_json(OUT/'validation.json',dict(passed=True,n_new_fits=5,n_reference_fits=10,
        checks=['Same source datasets and training-only scaling, linked by SHA256',
        'Likelihood matches direct GIG scale-mixture integration at initialization',
        'Analytic gradients checked by finite differences',
        'Small-data joint-to-conditional GH identity tested',
        'Four-chain Rhat<1.01, bulk/tail ESS>400, zero retained divergences',
        'Conditional W quadrature matches exact moments',
        '32-node predictive quantiles checked against 64-node CDF to 1e-8',
        'Saved means and densities reproduce scores']))
    wrows=[]
    for seed in base.SEEDS:
        wrows.append(dict(seed=seed,**json.loads((OUT/f'split_{seed}'/'ghp_zero'/'W_posterior.json').read_text())))
    pd.DataFrame(wrows).to_csv(OUT/'W_posterior.csv',index=False)
    print(summary.to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=base.SEEDS);parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--chain-workers',type=int,choices=(1,2,4),default=2)
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    write_json(OUT/'experiment.json',dict(model='zero-mean symmetric GHP',lambda_fixed=1.,omega_fixed=1.,
        beta=0.,mean='Zero on standardized targets; training mean in original units',
        splits=list(base.SEEDS),reference_folder=str(base.OUT),n_train=360,n_test=40,
        inference='HMC kernel/noise hyperparameters, analytically marginalized W',
        kernel='One ARD squared exponential plus noise; same log-parameter priors as GP/TP',
        W_prior_mean=gig_moments(1.,1.,1.)[0],
        comparison_note='TP learns nu; GHP fixes lambda and omega. W prior is not rescaled to unit mean.'))
    (OUT/'method.txt').write_text('Matched red-wine zero-mean GHP: same saved splits and training-only standardization as GP/TP.\n'
        'mu=beta=0 in standardized coordinates. Original-unit prior mean is training target mean.\n'
        'GIG(lambda=1,chi=psi=omega=1) fixed. Kernel and noise log priors exactly match GP/TP.\n'
        'W integrated analytically in likelihood; HMC samples kernel hyperparameters.\n'
        'Four chains; same sampler, warmup/draw counts, multistart initialization and convergence thresholds as GP/TP.\n'
        'Prediction integrates conditional GIG W and all retained hyperparameter draws.\n'
        'Analytic GH pointwise and joint densities; exact conditional moments; intervals via 32-node log-W Gauss-Hermite checked at 64 nodes.\n'
        'MAP is only an initializer, not the prediction estimator. No additional GP mu or beta.\n'
        'GIG mixing parameters fixed while TP learns nu: this is an intentional difference, not equal parameter counts.\n',encoding='utf-8')
    if not args.summarize:
        for seed in (base.SEEDS if args.seed is None else (args.seed,)):
            root=OUT/f'split_{seed}';folder=root/'ghp_zero';folder.mkdir(parents=True,exist_ok=True)
            source=base.OUT/f'split_{seed}'/'dataset.npz'
            with np.load(source) as z:data={k:z[k] for k in z.files}
            write_json(root/'data_reference.json',dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            target=Posterior(data['x_scaled'][data['train']],data['y_scaled'][data['train']])
            target.chain_workers=args.chain_workers
            if (folder/'scores.json').exists():continue
            samples,report=base.sample(target,folder,seed+200)
            predict(target,data,samples,folder)
    summarize()


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
