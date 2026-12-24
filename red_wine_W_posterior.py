"""Recover exact inverse-gamma conditional mixtures from saved TP HMC draws."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import numpy as np
import pandas as pd
from scipy import stats,optimize,special
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from red_wine_gp_tp_hmc import OUT,SEEDS,Posterior
from shared_beta_plugin_experiment import write_json

DEST=OUT/'W_posterior'


def main():
    DEST.mkdir(exist_ok=True);rows=[];components=[]
    for seed in SEEDS:
        root=OUT/f'split_{seed}'
        with np.load(root/'dataset.npz') as z:d={k:z[k] for k in z.files}
        sample_path=root/'tp/posterior.npz'
        with np.load(sample_path) as z:q=z['samples'].reshape(-1,z['samples'].shape[-1])
        cache=DEST/f'components_{seed}.npz'
        digest=hashlib.sha256(sample_path.read_bytes()).hexdigest()
        if cache.exists():
            with np.load(cache) as z:
                assert str(z['posterior_sha256'])==digest
                a,b=z['shape'],z['scale']
        else:
            target=Posterior(d['x_scaled'][d['train']],d['y_scaled'][d['train']],'tp')
            a=[];b=[]
            for i,draw in enumerate(q):
                p=target.evaluate(draw,False)
                a.append((p['nu']+target.n)/2)
                b.append((p['nu']-2+p['b'])/2)
                if i%2000==0:print(seed,'draw',i,'/',len(q),flush=True)
            a,b=np.array(a),np.array(b)
            np.savez_compressed(cache,shape=a,scale=b,posterior_sha256=digest)
        m=b/(a-1);v=m*m/(a-2)
        np.testing.assert_allclose(m,stats.invgamma.mean(a,scale=b),rtol=1e-12)
        np.testing.assert_allclose(v,stats.invgamma.var(a,scale=b),rtol=1e-12)
        mean=float(m.mean());within=float(v.mean());between=float(np.var(m));variance=within+between
        def cdf(w):return float(special.gammaincc(a,b/w).mean())
        def quantile(p):
            upper=max(float(mean),1.)
            while cdf(upper)<p:upper*=2
            return optimize.brentq(lambda w:cdf(w)-p,1e-12,upper,xtol=1e-12)
        low,med,high=[quantile(p) for p in (.025,.5,.975)]
        np.testing.assert_allclose([cdf(w) for w in (low,med,high)],[.025,.5,.975],atol=1e-10)
        row=dict(seed=seed,W_mean=mean,W_sd=np.sqrt(variance),W_median=med,W_q025=low,W_q975=high,
                 within_variance=within,between_variance=between,within_variance_fraction=within/variance,
                 conditional_cv_mean=float(np.mean(1/np.sqrt(a-2))),predictive_df_mean=float((2*a).mean()))
        for index,name in [(0,'kernel_variance'),(1,'noise')]:
            amp=np.exp(q[:,index])
            row['corr_W_'+name]=float((np.mean(m*amp)-mean*amp.mean())/(np.sqrt(variance)*amp.std()))
        rows.append(row);components.append((seed,a,b,m))
        print(row,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(DEST/'summary.csv',index=False)
    # Integrate the original nu hyperprior for the marginal prior p(W).
    nodes,weights=np.polynomial.hermite.hermgauss(100)
    nu=2+np.exp(np.log(3)+np.sqrt(2)*nodes);weights=weights/np.sqrt(np.pi)
    grid=np.geomspace(min(frame.W_q025.min()/5,.01),max(frame.W_q975.max()*2,5),500)
    prior=weights@stats.invgamma.pdf(grid[None,:],nu[:,None]/2,scale=(nu[:,None]-2)/2)
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for ax,(seed,a,b,m) in zip(axes.flat,components):
        pdf=np.array([np.mean(stats.invgamma.pdf(w,a,scale=b)) for w in grid])
        index=int(np.argmin(abs(m-np.median(m))))
        ax.plot(grid,pdf,label='Full posterior: average over hyperparameters')
        ax.plot(grid,prior,'k--',alpha=.7,label='Prior: average over prior nu')
        ax.plot(grid,stats.invgamma.pdf(grid,a[index],scale=b[index]),':',label='Conditional: one representative draw')
        ax.axvline(1,color='gray',lw=.6)
        ax.set(xscale='log',xlabel='W (log axis)',ylabel='Density with respect to W',title=f'Split {seed}')
    axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles,labels,loc='center',fontsize=9)
    fig.suptitle('Student-t mixing scale: full posterior versus fixed-hyperparameter conditional')
    fig.tight_layout();fig.savefig(DEST/'posterior.pdf');fig.savefig(DEST/'posterior.png',dpi=160);plt.close(fig)
    write_json(DEST/'method.json',dict(conditioning='W|theta,nu,y ~ IG((nu+n)/2,(nu-2+y^T C_theta^-1 y)/2)',
        full_posterior='Equal-weight mixture over every retained HMC draw; no new MCMC or W simulation.',
        variance='E[Var(W|theta,nu,y)] + Var(E[W|theta,nu,y]); population divisor S for empirical mixture.',
        conditional_cv='sqrt(2/(nu+n-4))',n_training=360,input_dimension=11,
        prior='Integrate original log(nu-2) Normal(log3,1) prior, not posterior nu; 100-node Gauss-Hermite.',
        representative='Actual retained hyperparameter draw nearest median of conditional W means; not MAP.',
        checks='Inverse-gamma moments independently checked against SciPy; mixture quantiles checked by CDF.',
        interpretation='Large n concentrates conditional W relatively, but hyperparameter uncertainty can keep marginal W broad.'))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
