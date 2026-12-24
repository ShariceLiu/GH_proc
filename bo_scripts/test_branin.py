"""Numerical validation for ARD targets, prediction and exact BO continuation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits
from branin import objective, reference_minimum
from multidim_bo import Model, ModelAcquisition, MODELS, se
from multi_model_bo import Model as OldModel, ModelAcquisition as OldAcquisition


class Checks(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[.1,.2],[.35,.8],[.7,.5]])
        self.y=np.array([-.8,.4,-.1])

    def test_known_minima_and_corner(self):
        ref=reference_minimum()
        u=(np.array(ref['x'])-[-5,0])/15
        np.testing.assert_allclose(objective(u),ref['value'],atol=1e-12)
        self.assertAlmostEqual(float(objective([1/3,0])),55.602112642270264)

    def test_all_ard_gradients(self):
        for name in MODELS:
            with self.subTest(model=name):
                m=Model(self.x,self.y,name)
                z=m.base+np.linspace(-.15,.2,len(m.base))
                lp,g=m.target(z)
                self.assertTrue(np.isfinite(lp))
                fd=[(m.target(z+delta)[0]-m.target(z-delta)[0])/2e-5 for delta in np.eye(len(z))*1e-5]
                np.testing.assert_allclose(g,fd,atol=2e-6,rtol=1e-5)

    def test_1d_reduces_to_previous_models(self):
        for name in MODELS:
            m=Model(self.x[:,:1],self.y,name);old=OldModel(self.x[:,0],self.y,name)
            z=m.base+np.linspace(-.1,.1,len(m.base))
            np.testing.assert_allclose(m.target(z)[0],old.target(z)[0],atol=1e-10)
            np.testing.assert_allclose(m.target(z)[1],old.target(z)[1],atol=1e-10)
            for method in ('map','nuts','slice'):
                acq=ModelAcquisition(m,z[None,:],method)
                ref=OldAcquisition(old,z[None,:],method)
                np.testing.assert_allclose(acq([[.2],[.6]]),ref([.2,.6]),atol=1e-10)

    def test_2d_gaussian_conditionals(self):
        xp=np.array([[.2,.4],[.9,.6]])
        for name in ('ghp_beta_gp','ghp_mu_gp','gp_mu_gp','stp_mu_gp'):
            m=Model(self.x,self.y,name);q=m.physical(m.base)
            v,b,k=np.exp(q[:3]);w=np.exp(q[3:5]);bw=np.exp(q[5:7])
            W=1. if m.gp else np.exp(q[-1]);factor=W**2 if m.power==2 else 1.
            C=W*(se(self.x,self.x,v,w)+k*np.eye(3))+factor*se(self.x,self.x,b,bw)
            cross=W*se(xp,self.x,v,w)+factor*se(xp,self.x,b,bw)
            expected_mean=cross@linalg.solve(C,self.y,assume_a='pos')
            expected_var=W*v+factor*b-np.diag(cross@linalg.solve(C,cross.T,assume_a='pos'))
            mean,var,_=ModelAcquisition(m,m.base[None,:],'nuts').components(xp)
            np.testing.assert_allclose(mean[0],expected_mean,atol=1e-12)
            np.testing.assert_allclose(var[0],expected_var,atol=1e-12)

    def test_resume_all_24_combinations(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='branin_validation_',dir=root/'bo_figure') as temp:
            base=Path(temp)
            cmd=[sys.executable,'-B',str(root/'bo_scripts/run_branin.py'),
                 '--seed','0','--max-tree-depth','3','--warmup','50','--samples','8','--map-starts','2',
                 '--acquisition-draws','2','--grid-size','7','--acquisition-starts','1']
            for folder,steps in [('full',2),('resume',1),('resume',2)]:
                result=subprocess.run(cmd+['--steps',str(steps),'--output',str(base/folder)],
                                      cwd=root,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            for name in MODELS:
                for method in ('map','nuts','slice'):
                    relative=Path('seed_000')/name/method
                    a=json.loads((base/'full'/relative/'checkpoint.json').read_text())
                    b=json.loads((base/'resume'/relative/'checkpoint.json').read_text())
                    for key in ('u','y','chain_endpoints','completed_steps'):
                        self.assertEqual(a[key],b[key],(name,method,key))
                    self.assertEqual(np.asarray(a['u']).shape,(7,2))
                    self.assertTrue(np.all(np.min(np.linalg.norm(np.asarray(a['u'])[5:,None,:]-np.asarray(a['u'])[None,:5,:],axis=-1),axis=1)>1e-6))


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
