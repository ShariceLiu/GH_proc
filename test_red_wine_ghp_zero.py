import unittest
import numpy as np
from scipy import optimize
from red_wine_ghp_zero_hmc import Posterior, gh_logpdf, w_rule
from GH_fixed_function import gig_moments


class GHPTests(unittest.TestCase):
    def test_gradients_and_normalization(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(12,3));y=rng.normal(size=12)
        target=Posterior(x,y)
        for shift in (0.,.3,-.4):
            q=target.center+shift
            analytic=target.evaluate(q)[1]
            numeric=optimize._numdiff.approx_derivative(lambda t:target.evaluate(t)[0],q,method='3-point').ravel()
            np.testing.assert_allclose(analytic,numeric,atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose(target.evaluate(q,False)['ll'],target.reference_logpdf(q),atol=1e-9)

    def test_joint_conditional_identity(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(10,2));y=rng.normal(size=10)
        train=Posterior(x[:6],y[:6]);full=Posterior(x,y);q=train.center
        mean,C,info=train.conditional(q,x[6:])
        conditional=gh_logpdf(y[6:]-mean,C,info['p'],info['chi'],1.)
        difference=full.evaluate(q,False)['ll']-train.evaluate(q,False)['ll']
        np.testing.assert_allclose(conditional,difference,atol=1e-9)

    def test_w_quadrature(self):
        chis=np.array([1.,30.,300.,3000.,1e5]);p=-179.
        W,lw=w_rule(p,chis,32);weights=np.exp(lw)
        for i,chi in enumerate(chis):
            mean,var=gig_moments(p,chi,1.)
            np.testing.assert_allclose(weights[i]@W[i],mean,rtol=1e-8)
            np.testing.assert_allclose(weights[i]@(W[i]-mean)**2,var,rtol=1e-7)


if __name__=='__main__':unittest.main()
