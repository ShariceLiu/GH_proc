"""Independent checks for the collapsed learned-nu TP and GP targets."""
import unittest
import numpy as np
from scipy import optimize,stats
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from red_wine_gp_tp_hmc import Posterior
from GH_zero_tabular_bayes import mixture_logpdf,mixture_quantile
from scipy.special import logsumexp


class PosteriorTest(unittest.TestCase):
    def test_varying_df_predictive_mixture(self):
        means=np.array([[0.,1.],[1.,2.],[-1.,.5]])
        scales=np.array([[1.,2.],[.5,1.],[2.,.8]])
        df=np.array([363.,370.,390.])[:,None]
        weights=np.array([.2,.3,.5]);truth=np.array([.8,-.4])
        reference=logsumexp(np.log(weights[:,None])+stats.t.logpdf(truth,df,loc=means,scale=scales),axis=0)
        np.testing.assert_allclose(mixture_logpdf(truth,means,scales,weights,df),reference,atol=1e-12)
        for probability in (.025,.975):
            q=mixture_quantile(probability,means,scales,weights,df)
            np.testing.assert_allclose(weights@stats.t.cdf(q,df,loc=means,scale=scales),probability,atol=1e-12)

    def test_gradients_and_joint_conditioning(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(9,2));y=rng.normal(size=9)
        xp=rng.normal(size=(3,2));yp=rng.normal(size=3)
        for model in ('gp','tp'):
            target=Posterior(x,y,model)
            for shift in (-.6,.1,.8):
                q=target.center+shift
                _,gradient=target.evaluate(q)
                h=1e-5
                numerical=np.array([(target.evaluate(q+h*e)[0]-target.evaluate(q-h*e)[0])/(2*h) for e in np.eye(len(q))])
                np.testing.assert_allclose(gradient,numerical,atol=1e-6)
                mean,C,df=target.predict(q,xp)
                v,k=np.exp(q[:2]);w=np.exp(q[2:4]);xx=np.vstack([x,xp])
                A=v*np.exp(-.5*cdist(xx*np.sqrt(w),xx*np.sqrt(w),'sqeuclidean'))+k*np.eye(12)
                if model=='gp':
                    joint=stats.multivariate_normal.logpdf(np.r_[y,yp],cov=A)
                    conditional=stats.multivariate_normal.logpdf(yp,mean=mean,cov=C)
                else:
                    nu=2+np.exp(q[-1])
                    joint=stats.multivariate_t.logpdf(np.r_[y,yp],shape=A*(nu-2)/nu,df=nu)
                    conditional=stats.multivariate_t.logpdf(yp,loc=mean,shape=C,df=df)
                np.testing.assert_allclose(joint-target.evaluate(q,False)['ll'],conditional,atol=1e-9)


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
