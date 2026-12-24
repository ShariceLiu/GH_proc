import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import multivariate_normal
from red_wine_gp_mean_hmc import Posterior

class MeanGPTests(unittest.TestCase):
    def test_gradient_and_conditioning(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(12,3));y=rng.normal(size=12)
        train=Posterior(x[:8],y[:8]);full=Posterior(x,y)
        for shift in (0.,.4,-.7):
            q=train.center+shift
            np.testing.assert_allclose(train.evaluate(q)[1],approx_derivative(lambda z:train.evaluate(z)[0],q).ravel(),atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(train.evaluate(q,False)['ll'],train.reference_logpdf(q),atol=1e-10)
            mean,C,_=train.predict(q,x[8:])
            np.testing.assert_allclose(multivariate_normal.logpdf(y[8:],mean=mean,cov=C),
                full.evaluate(q,False)['ll']-train.evaluate(q,False)['ll'],atol=1e-9)

if __name__=='__main__':unittest.main()
