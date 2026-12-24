"""Four-dimensional gradients and finite-candidate/checkpoint checks."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from matern_bo import Model,MODELS
from pd1_bo import select_candidate,load_table
from run_pd1 import ROOT,DEFAULT_DATA


class Checks(unittest.TestCase):
    def test_gradients_4d(self):
        rng=np.random.default_rng(55);x=rng.random((6,4));y=rng.normal(size=6)
        for name in MODELS:
            m=Model(x,y,name);z=m.base+np.linspace(-.2,.2,len(m.base))
            lp,g=m.target(z);self.assertTrue(np.isfinite(lp))
            fd=[(m.target(z+d)[0]-m.target(z-d)[0])/2e-5 for d in np.eye(len(z))*1e-5]
            np.testing.assert_allclose(g,fd,atol=2e-6,rtol=1e-5)

    def test_selection(self):
        x=np.random.default_rng(4).random((23,4))
        acq=lambda u:u[:,0]+2*u[:,1]
        observed=[1,8,14]
        a=select_candidate(acq,x,observed,3);b=select_candidate(acq,x,observed,100)
        self.assertEqual(a[0],b[0]);np.testing.assert_array_equal(a[3],b[3])
        self.assertNotIn(a[0],observed)
        remaining=np.setdiff1d(np.arange(23),observed)
        self.assertEqual(a[0],remaining[np.argmax(acq(x[remaining]))])

    def test_real_table_and_resume(self):
        u,x,y,metadata=load_table(DEFAULT_DATA)
        self.assertEqual(u.shape[1],4);self.assertTrue(np.all((y>=0)&(y<=1)))
        with tempfile.TemporaryDirectory(prefix='pd1_validation_',dir=ROOT/'bo_figure') as temp:
            base=Path(temp)
            cmd=[sys.executable,'-B',str(ROOT/'bo_scripts/run_pd1.py'),'--seed','0',
                 '--models','gp_zero','ghp_beta_gp','stp_mu_gp','--warmup','50','--samples','8',
                 '--map-starts','4','--max-tree-depth','3','--acquisition-draws','2']
            for folder,steps in [('full',2),('resume',1),('resume',2)]:
                r=subprocess.run(cmd+['--output',str(base/folder),'--steps',str(steps)],capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            for name in ('gp_zero','ghp_beta_gp','stp_mu_gp'):
                for method in ('map','nuts','slice'):
                    relative=Path(DEFAULT_DATA.name)/'seed_000'/name/method/'checkpoint.json'
                    a=json.loads((base/'full'/relative).read_text());b=json.loads((base/'resume'/relative).read_text())
                    for key in ('ids','u','y','chain_endpoints','completed_steps'):self.assertEqual(a[key],b[key])
                    self.assertEqual(len(set(a['ids'])),7)
                    np.testing.assert_array_equal(a['y'],y[a['ids']])


if __name__=='__main__':unittest.main()
