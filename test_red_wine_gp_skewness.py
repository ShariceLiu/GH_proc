import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy import stats
from scipy.spatial.distance import cdist
from red_wine_gp_skewness_hmc import Posterior

class SkewnessTests(unittest.TestCase):
    def test_gradient_density_and_conditioning(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(12,3));y=rng.normal(size=12)
        train=Posterior(x[:8],y[:8]);full=Posterior(x,y)
        for shift in (0.,.4,-.7):
            q=train.center+shift
            np.testing.assert_allclose(train.evaluate(q)[1],approx_derivative(lambda z:train.evaluate(z)[0],q).ravel(),atol=2e-6,rtol=2e-6)
            p=train.evaluate(q,False)
            np.testing.assert_allclose(p['ll'],train.reference_logpdf(q),atol=1e-10)
            raw=train.original(q)
            W=np.exp(q[-1]);v,k=np.exp(raw[:2]);w=np.exp(raw[2:2+train.d])
            a=np.exp(raw[2+train.d]);u=np.exp(raw[3+train.d:])
            K=v*np.exp(-.5*cdist(train.x*np.sqrt(w),train.x*np.sqrt(w),'sqeuclidean'))
            S=a*np.exp(-.5*cdist(train.x*np.sqrt(u),train.x*np.sqrt(u),'sqeuclidean'))
            np.testing.assert_allclose(p['ll'],stats.multivariate_normal.logpdf(train.y,cov=W*(K+k*np.eye(train.n))+W**2*S),atol=1e-10)
            prior=stats.norm.logpdf(raw,train.gaussian.center,train.gaussian.sd).sum()
            prior+=stats.geninvgauss.logpdf(np.exp(q[-1]),1,1)+q[-1]
            np.testing.assert_allclose(p['logp'],p['ll']+prior,atol=1e-10)
            mean,C,_=train.predict(q,x[8:])
            np.testing.assert_allclose(stats.multivariate_normal.logpdf(y[8:],mean=mean,cov=C),full.evaluate(q,False)['ll']-p['ll'],atol=1e-9)

if __name__=='__main__':unittest.main()
