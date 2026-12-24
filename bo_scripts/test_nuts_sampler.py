"""Check the analytic autograd bridge and NUTS against a known Gaussian."""
import unittest
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from nuts_sampler import AnalyticPotential, sample_nuts


class Checks(unittest.TestCase):
    def test_bridge(self):
        precision=np.array([[2.,.7],[.7,1.]])
        def target(x):return -.5*x@precision@x, -precision@x
        x=torch.tensor([.3,-.2],dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda q:AnalyticPotential.apply(q,target),(x,)))

    def test_correlated_gaussian(self):
        covariance=np.array([[1.,.7],[.7,1.]])
        precision=np.linalg.inv(covariance)
        def target(x):return -.5*x@precision@x, -precision@x
        draws,diag,extra=sample_nuts(target,np.array([[1.,-1.],[-1.,1.]]),seed=23,
                                    warmup=200,draws=800,target_accept=.85,max_tree_depth=6,
                                    exchange=lambda x:x[::-1].copy())
        flat=draws.reshape(-1,2)
        np.testing.assert_allclose(flat.mean(axis=0),[0.,0.],atol=.15)
        np.testing.assert_allclose(np.cov(flat.T),covariance,atol=.2)
        self.assertEqual(diag['divergences'],0)
        self.assertTrue(np.all(extra['leapfrog_steps']>=1))
        self.assertEqual(extra['inverse_mass_matrix'].shape,(2,2,2))
        self.assertTrue(extra['label_swaps'].all())


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
