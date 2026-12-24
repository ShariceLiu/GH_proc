"""Check the 1D adapter and exact checkpoint continuation for all 24 arms."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from run_model_comparison_matern import Model, ModelAcquisition, MODELS
from matern_bo import ModelAcquisition as NativeAcquisition


class Checks(unittest.TestCase):
    def test_gradients_and_scalar_acquisition(self):
        x=np.array([[.1],[.35],[.7]])
        y=np.array([-.8,.4,-.1])
        for name in MODELS:
            with self.subTest(model=name):
                model=Model(x,y,name)
                z=model.base+np.linspace(-.15,.2,len(model.base))
                lp,grad=model.target(z)
                self.assertTrue(np.isfinite(lp))
                fd=[(model.target(z+d)[0]-model.target(z-d)[0])/2e-5
                    for d in np.eye(len(z))*1e-5]
                np.testing.assert_allclose(grad,fd,atol=2e-6,rtol=1e-5)
                for method in ('map','nuts','slice'):
                    acq=ModelAcquisition(model,z[None,:],method)
                    native=NativeAcquisition(model,z[None,:],method)
                    np.testing.assert_allclose(acq([.2,.8]),native(np.array([[.2],[.8]])))
                    (u,ei),grid,values=acq.maximize()
                    self.assertEqual(grid.shape,(1001,))
                    self.assertTrue(np.isfinite(values).all())
                    self.assertGreaterEqual(ei,0.)
                    self.assertGreater(np.min(np.abs(x[:,0]-u)),1e-5)
                    self.assertTrue(0<=u<=1)

    def test_resume_all_24_combinations(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='one_d_matern_validation_',dir=root/'bo_figure') as tmp:
            base=Path(tmp)
            cmd=[sys.executable,'-B',str(root/'bo_scripts/run_model_comparison_matern.py'),
                 '--seed','0','--max-tree-depth','3','--warmup','50','--samples','8',
                 '--map-starts','2','--acquisition-draws','2']
            for folder,steps in [('full',2),('resume',1),('resume',2)]:
                result=subprocess.run(cmd+['--steps',str(steps),'--output',str(base/folder)],
                                      cwd=root,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            config=json.loads((base/'full/seed_000/experiment.json').read_text())
            self.assertEqual(config['kernel'],'Matern-5/2')
            for name in MODELS:
                for method in ('map','nuts','slice'):
                    relative=Path('seed_000')/name/method
                    a=json.loads((base/'full'/relative/'checkpoint.json').read_text())
                    b=json.loads((base/'resume'/relative/'checkpoint.json').read_text())
                    for key in ('u','y','chain_endpoints','completed_steps'):
                        self.assertEqual(a[key],b[key],(name,method,key))
                    self.assertEqual(np.asarray(a['u']).shape,(7,))


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
