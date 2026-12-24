"""Numerical checks only; does not run BO or MCMC experiments."""
import unittest
import numpy as np
from scipy import stats
from threadpoolctl import threadpool_limits
from matern_bo import Model as FixedModel, ModelAcquisition as FixedAcquisition
from matern_inferred_mixing_bo import Model, ModelAcquisition, MODELS


class Checks(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[.1],[.35],[.7]])
        self.y=np.array([-.8,.4,-.1])

    def test_targets_and_gradients(self):
        for name in MODELS:
            model=Model(self.x,self.y,name)
            fixed=FixedModel(self.x,self.y,name)
            for value in (-1.3,0.,1.7):
                with self.subTest(model=name,value=value):
                    q=fixed.physical(fixed.base)+np.linspace(-.1,.2,len(fixed.base))
                    lp0,_=fixed.target(fixed.effective(q))
                    if model.gp:
                        physical=q
                        expected=lp0
                    elif model.student:
                        eta=np.log(3)+value/2
                        physical=np.r_[q[:-1],eta,q[-1]]
                        nu=2+np.exp(eta); W=np.exp(q[-1])
                        expected=lp0+stats.invgamma.logpdf(W,nu/2,scale=(nu-2)/2)-stats.invgamma.logpdf(W,2.5,scale=1.5)+stats.norm.logpdf(eta,np.log(3),1)
                    else:
                        lam=value; eta=value/2; omega=np.exp(eta); W=np.exp(q[-1])
                        physical=np.r_[q[:-1],lam,eta,q[-1]]
                        expected=lp0+stats.geninvgauss.logpdf(W,lam,omega)-stats.geninvgauss.logpdf(W,1,1)+stats.norm.logpdf(lam,1,2)+stats.norm.logpdf(eta)
                    z=model.effective(physical)
                    np.testing.assert_allclose(model.physical(z),physical,atol=1e-14)
                    lp,g=model.target(z)
                    self.assertAlmostEqual(lp,expected,places=10)
                    fd=[(model.target(z+d)[0]-model.target(z-d)[0])/2e-5 for d in np.eye(len(z))*1e-5]
                    np.testing.assert_allclose(g,fd,rtol=2e-5,atol=3e-6)

    def test_prediction_at_fixed_values_and_changed_values(self):
        xp=np.array([[.2],[.8]])
        for name in MODELS:
            model=Model(self.x,self.y,name)
            fixed=FixedModel(self.x,self.y,name)
            for method in ('map','nuts','slice'):
                with self.subTest(model=name,method=method):
                    acq=ModelAcquisition(model,model.base[None,:],method)
                    old=FixedAcquisition(fixed,fixed.base[None,:],method)
                    np.testing.assert_allclose(acq(xp),old(xp),rtol=1e-11,atol=1e-12)
                    if not model.gp:
                        z=model.base.copy();z[-2]+=.7
                        altered=ModelAcquisition(model,z[None,:],method)
                        self.assertTrue(np.isfinite(altered(xp)).all())
                        self.assertTrue((altered(xp)>=0).all())
                        if model.zero or model.constant or method=='map':
                            self.assertGreater(np.max(np.abs(altered(xp)-acq(xp))),1e-8)


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
