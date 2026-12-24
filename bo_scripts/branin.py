"""Standard noiseless Branin on [-5,10] x [0,15], minimized.

Reference: https://www.sfu.ca/~ssurjano/branin.html
The optimizer sees normalized inputs u in [0,1]^2 and queried outputs only.
"""
import numpy as np


def physical_inputs(u):
    u = np.asarray(u, dtype=float)
    if u.ndim not in (1, 2) or u.shape[-1] != 2 or not np.isfinite(u).all():
        raise ValueError('Expected a finite point [2] or points [n,2]')
    return np.array([-5., 0.])+15*u


def objective(u):
    x = physical_inputs(u)
    x1, x2 = x[..., 0], x[..., 1]
    return (x2-5.1/(4*np.pi**2)*x1**2+5/np.pi*x1-6)**2+10*(1-1/(8*np.pi))*np.cos(x1)+10


def reference_minimum():
    return dict(value=float(5/(4*np.pi)),
                x=[[-float(np.pi), 12.275], [float(np.pi), 2.275], [float(3*np.pi), 2.475]],
                used_only_for_scoring=True)
