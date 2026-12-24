"""Seed 27027: GHP with a latent zero-mean GP beta, fixed GIG(1,1,1)."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits
import red_wine_gp_tp_hmc as base
import red_wine_gp_mean_hmc as mean_gp
from red_wine_ghp_zero_hmc import log_z
from shared_beta_plugin_experiment import write_json

SEED=27027
OUT=base.ROOT/'figure/red_wine_gp_skewness_hmc_seed27027'


class Posterior:
    """Sample effective log amplitudes A=Wv, N=Wk, B=W^2a and log W.

    Original log kernel priors match the GP+GP-mean experiment. The linear
    transformation between original/effective log coordinates has determinant
    one. Only the GIG density (defined in W) needs the exp(log W) Jacobian.
    """
    def __init__(self,x,y):
        self.gaussian=mean_gp.Posterior(x,y)
        self.x,self.y,self.n,self.d=x,y,len(y),x.shape[1]
        self.model='gp'  # Each conditional predictive component is Gaussian.
        self.center=np.r_[self.gaussian.center,0.]
        self.sd=np.r_[self.gaussian.sd,1.]  # W entry is initialization only.
        self.dim=len(self.center);self.chain_workers=4
        self.power=np.zeros(self.dim-1);self.power[[0,1]]=1
        self.power[2+self.d]=2
        self.parameter_names=['effective_residual_variance','effective_noise']+[f'residual_inverse_length_squared_{j+1}' for j in range(self.d)]+['effective_beta_variance']+[f'beta_inverse_length_squared_{j+1}' for j in range(self.d)]+['W']

    def original(self,q):
        return q[:-1]-self.power*q[-1]

    def evaluate(self,q,gradient=True):
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                t=q[-1];raw=self.original(q)
                z=(raw-self.gaussian.center)/self.gaussian.sd
                prior=-.5*z@z-np.log(self.gaussian.sd*np.sqrt(2*np.pi)).sum()
                # lambda=chi=psi=1, including dW/dt.
                wp=t-np.cosh(t)-log_z(1.,1.,1.)
                if not gradient:
                    p=self.gaussian.evaluate(q[:-1],False)
                    p['logp']=p['ll']+prior+wp
                    return p
                lp,g=self.gaussian.evaluate(q[:-1])
                oldz=(q[:-1]-self.gaussian.center)/self.gaussian.sd
                likelihood=lp+.5*oldz@oldz+np.log(self.gaussian.sd*np.sqrt(2*np.pi)).sum()
                likelihood_gradient=g+oldz/self.gaussian.sd
                pg=-z/self.gaussian.sd
                return float(likelihood+prior+wp),np.r_[likelihood_gradient+pg,-self.power@pg+1-np.sinh(t)]
        except (FloatingPointError,OverflowError,np.linalg.LinAlgError):
            if gradient:return -np.inf,np.zeros(self.dim)
            raise

    def reference_logpdf(self,q):
        return self.gaussian.reference_logpdf(q[:-1])

    def predict(self,q,xp):
        return self.gaussian.predict(q[:-1],xp)


def summarize(data,target,samples):
    folder=OUT/'ghp_beta'
    frame=pd.read_csv(mean_gp.OUT/'comparison.csv')
    score=json.loads((folder/'scores.json').read_text());score.pop('chain_scores');score['model']='GHP + GP beta'
    frame=pd.concat([frame,pd.DataFrame([score])],ignore_index=True)
    frame.to_csv(OUT/'comparison.csv',index=False)
    metrics=['mse','rmse','pointwise_nlpd','joint_log_predictive','coverage_95']
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Red wine, seed 27027: identical 360/40 split, full Bayesian HMC, original-unit scores. GHP fixes $\lambda=\omega=1$. GP mean and GP skewness functions are integrated out.}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & MSE & RMSE & NLPD & Joint log predictive & Coverage (\%) \\',r'\midrule']
    for _,row in frame.iterrows():
        label=row['model'].replace('beta',r'$\beta$')
        lines.append(label+' & '+' & '.join(f'{row[m]*(100 if m=="coverage_95" else 1):.5f}' for m in metrics)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (OUT/'comparison.tex').write_text('\n'.join(lines),encoding='utf-8')
    raw=samples.reshape(-1,target.dim).copy()
    raw[:,:-1]-=raw[:,-1,None]*target.power
    physical=np.exp(raw)
    names=['residual_variance','noise']+[f'residual_inverse_length_squared_{j+1}' for j in range(target.d)]+['beta_variance']+[f'beta_inverse_length_squared_{j+1}' for j in range(target.d)]+['W']
    pd.DataFrame(dict(parameter=names,mean=physical.mean(0),sd=physical.std(0,ddof=1),q025=np.quantile(physical,.025,axis=0),q975=np.quantile(physical,.975,axis=0))).to_csv(folder/'original_parameters.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(folder/'predictions.npz') as z:
        np.testing.assert_array_equal(z['truth'],data['y'][data['test']])
        np.testing.assert_allclose(np.mean((z['truth']-z['mean'])**2),score['mse'],atol=1e-12)
        np.testing.assert_allclose(-z['pointwise_logpdf'].mean(),score['pointwise_nlpd'],atol=1e-12)
        assert np.all(z['variance']>0) and np.isfinite(z['ci']).all()
        fig,ax=plt.subplots(figsize=(5,4))
        ax.vlines(z['truth'],z['ci'][:,0],z['ci'][:,1],alpha=.4)
        ax.scatter(z['truth'],z['mean'],s=15);ax.plot([2,9],[2,9],'k--',lw=.8)
        ax.set(title='GHP + GP beta: seed 27027',xlabel='Observed quality',ylabel='Predicted quality (95% interval)')
        fig.tight_layout();fig.savefig(OUT/'regression.pdf');plt.close(fig)
    report=json.loads((folder/'sampling_report.json').read_text())
    assert report['passed']
    write_json(OUT/'validation.json',dict(passed=True,sampling=report,checks=['Gradient and independent likelihood checked','Exact saved split reused','Prediction MSE/NLPD recomputed']))
    print(frame[['model']+metrics].to_string(index=False),flush=True)


def main():
    folder=OUT/'ghp_beta';folder.mkdir(parents=True,exist_ok=True)
    source=base.OUT/f'split_{SEED}'/'dataset.npz'
    with np.load(source) as z:data={k:z[k] for k in z.files}
    target=Posterior(data['x_scaled'][data['train']],data['y_scaled'][data['train']])
    write_json(OUT/'experiment.json',dict(seed=SEED,dataset=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model='beta~GP(0,Sigma_beta); y|beta,W~N(W beta,W(K+kI)); W~GIG(lambda=1,chi=1,psi=1)',
        collapsed_covariance='W(K+kI)+W^2 Sigma_beta',
        prior_center=target.gaussian.center,prior_sd=target.gaussian.sd,
        prior_note='Original log kernel priors match GP+GP mean, with smoother beta kernel prior; GIG includes log-W Jacobian.',
        inference='Four-chain HMC over kernel/noise parameters and W; beta analytically marginalized',
        caveat='Zero-mean GP beta gives a symmetric prior after beta integration; this does not impose a population skew direction.'))
    if not (folder/'scores.json').exists():
        samples,report=base.sample(target,folder,SEED+400)
        score=base.predict(target,data,samples,folder);score['model']='ghp_beta';write_json(folder/'scores.json',score)
    else:
        with np.load(folder/'posterior.npz') as z:samples=z['samples']
    summarize(data,target,samples)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
