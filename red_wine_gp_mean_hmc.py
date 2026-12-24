"""One saved red-wine split: full Bayesian GP with an independent GP mean."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.spatial.distance import squareform, cdist
from threadpoolctl import threadpool_limits
import red_wine_gp_tp_hmc as base
from shared_beta_plugin_experiment import write_json

SEED=27027
OUT=base.ROOT/'figure/red_wine_gp_mean_hmc_seed27027'


class Posterior(base.Posterior):
    def __init__(self,x,y):
        super().__init__(x,y,'gp')
        self.center=np.r_[self.center,0.,np.full(self.d,np.log(1/(10*self.d)))]
        self.sd=np.r_[self.sd,2.,np.ones(self.d)]
        self.dim=len(self.center);self.chain_workers=4
        self.parameter_names=['residual_variance','noise']+[f'residual_inverse_length_squared_{j+1}' for j in range(self.d)]+['mean_variance']+[f'mean_inverse_length_squared_{j+1}' for j in range(self.d)]

    def kernels(self,q):
        v,k=np.exp(q[:2]);w=np.exp(q[2:2+self.d])
        a=np.exp(q[2+self.d]);u=np.exp(q[3+self.d:])
        K=squareform(v*np.exp(-.5*(w@self.dist)));K[self.diag]=v
        M=squareform(a*np.exp(-.5*(u@self.dist)));M[self.diag]=a
        return K,M,k,w,u

    def evaluate(self,q,gradient=True):
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                K,M,k,w,u=self.kernels(q);C=K+M;C[self.diag]+=k
                L=linalg.cholesky(C,lower=True,check_finite=False)
                alpha=linalg.cho_solve((L,True),self.y,check_finite=False)
                ll=-.5*self.n*np.log(2*np.pi)-np.log(L.diagonal()).sum()-.5*self.y@alpha
                z=(q-self.center)/self.sd;lp=ll-.5*z@z-np.log(self.sd*np.sqrt(2*np.pi)).sum()
                if not gradient:return dict(logp=lp,ll=ll,L=L,alpha=alpha)
                lower,info=linalg.lapack.dpotri(L,lower=1)
                if info:raise np.linalg.LinAlgError('POTRI')
                inv=lower+lower.T;inv[self.diag]*=.5
                score=.5*(np.outer(alpha,alpha)-inv);sk=score*K;sm=score*M
                g=np.r_[sk.sum(),k*np.trace(score),-.5*w*(self.dist@(2*squareform(sk,checks=False))),
                    sm.sum(),-.5*u*(self.dist@(2*squareform(sm,checks=False)))]
                return float(lp),g-z/self.sd
        except (FloatingPointError,OverflowError,np.linalg.LinAlgError):
            if gradient:return -np.inf,np.zeros(self.dim)
            raise

    def reference_logpdf(self,q):
        K,M,k,_,_=self.kernels(q)
        return stats.multivariate_normal.logpdf(self.y,cov=K+M+k*np.eye(self.n))

    def predict(self,q,xp):
        p=self.evaluate(q,False);v,k=np.exp(q[:2]);w=np.exp(q[2:2+self.d]);a=np.exp(q[2+self.d]);u=np.exp(q[3+self.d:])
        def cov(x,z):
            return v*np.exp(-.5*cdist(x*np.sqrt(w),z*np.sqrt(w),'sqeuclidean'))+a*np.exp(-.5*cdist(x*np.sqrt(u),z*np.sqrt(u),'sqeuclidean'))
        B=cov(self.x,xp);solved=linalg.solve_triangular(p['L'],B,lower=True,check_finite=False)
        C=cov(xp,xp)+k*np.eye(len(xp))-solved.T@solved
        return B.T@p['alpha'],.5*(C+C.T),np.inf


def summarize(data):
    paths={'GP':base.OUT/f'split_{SEED}'/'gp','TP':base.OUT/f'split_{SEED}'/'tp',
        'GHP zero':base.ROOT/f'figure/red_wine_ghp_zero_hmc_five_splits/split_{SEED}/ghp_zero',
        'GP + GP mean':OUT/'gp_mean'}
    rows=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(15,4),sharex=True,sharey=True)
    for ax,(label,folder) in zip(axes,paths.items()):
        score=json.loads((folder/'scores.json').read_text());score.pop('chain_scores');score['model']=label
        rows.append(score)
        with np.load(folder/'predictions.npz') as z:
            np.testing.assert_array_equal(z['truth'],data['y'][data['test']])
            np.testing.assert_allclose(np.mean((z['truth']-z['mean'])**2),score['mse'],atol=1e-12)
            np.testing.assert_allclose(-z['pointwise_logpdf'].mean(),score['pointwise_nlpd'],atol=1e-12)
            assert (z['variance']>0).all() and np.isfinite(z['ci']).all()
            ax.vlines(z['truth'],z['ci'][:,0],z['ci'][:,1],alpha=.4)
            ax.scatter(z['truth'],z['mean'],s=12);ax.plot([2,9],[2,9],'k--',lw=.8)
            ax.set(title=label,xlabel='Observed quality',ylabel='Predicted quality (95% interval)')
    fig.suptitle(f'Red wine, seed {SEED}: 360 training / 40 test')
    fig.tight_layout();fig.savefig(OUT/'regression.pdf');fig.savefig(OUT/'regression.png',dpi=130);plt.close(fig)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'comparison.csv',index=False)
    metrics=['mse','rmse','pointwise_nlpd','joint_log_predictive','coverage_95']
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Red wine, seed 27027, identical 360/40 split. Full Bayesian HMC; original-unit scores. GP mean is marginalized, not plugged in. GHP fixes $\lambda=\omega=1$; TP learns $\nu$.}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & MSE & RMSE & NLPD & Joint log predictive & Coverage (\%) \\',r'\midrule']
    for row in rows:
        lines.append(row['model']+' & '+' & '.join(f'{row[m]*(100 if m=="coverage_95" else 1):.5f}' for m in metrics)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}']);(OUT/'comparison.tex').write_text('\n'.join(lines),encoding='utf-8')
    write_json(OUT/'validation.json',dict(passed=True,checks=['Analytic gradients and independent Gaussian likelihood checked',
        'Same saved split and training-only scaling','Saved predictions reproduce MSE/NLPD',
        'Four-chain convergence thresholds passed'],sampling=json.loads((OUT/'gp_mean/sampling_report.json').read_text())))
    print(frame[['model']+metrics].to_string(index=False),flush=True)


def main():
    folder=OUT/'gp_mean';folder.mkdir(parents=True,exist_ok=True)
    source=base.OUT/f'split_{SEED}'/'dataset.npz'
    with np.load(source) as z:data={k:z[k] for k in z.files}
    target=Posterior(data['x_scaled'][data['train']],data['y_scaled'][data['train']])
    write_json(OUT/'experiment.json',dict(seed=SEED,dataset=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model='mu~GP(0,K_mu), g~GP(0,K_g), y=mu+g+epsilon; independent priors',
        prior_center=target.center,prior_sd=target.sd,parameter_names=target.parameter_names,
        prior_note='Residual and noise priors unchanged. Mean amplitude log N(0,4); mean inverse squared length scales log N(log(1/(10D)),1).',
        inference='Both Gaussian functions marginalized; full HMC hyperparameter uncertainty, no plug-in mean',
        interpretation='Two-SE GP; decomposition informed by a smoother mean-kernel prior, not uniquely identified by likelihood'))
    if not (folder/'scores.json').exists():
        samples,report=base.sample(target,folder,SEED+300)
        score=base.predict(target,data,samples,folder);score['model']='gp_mean';write_json(folder/'scores.json',score)
    summarize(data)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
