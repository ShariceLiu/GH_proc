"""Pyro NUTS using the existing analytic NumPy log-density gradients.

The autograd bridge changes neither the density nor its coordinates. Chains
run sequentially on CPU in float64, with independent deterministic seeds.
"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent/'_vendor'))
import pyro
from pyro.infer.mcmc import NUTS


class AnalyticPotential(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, target):
        lp, gradient = target(q.detach().cpu().numpy())
        ctx.save_for_backward(q.new_tensor(-np.asarray(gradient)))
        return q.new_tensor(-lp)

    @staticmethod
    def backward(ctx, incoming):
        gradient, = ctx.saved_tensors
        return incoming*gradient, None


class RecordedNUTS(NUTS):
    """Count integrator steps; compose NUTS with the pilot's valid label MH move."""
    def __init__(self, target, exchange=None, **kwargs):
        self.target = target
        self.exchange = exchange
        self.leapfrogs = 0
        self.swapped = False
        super().__init__(potential_fn=lambda state: AnalyticPotential.apply(state['q'], target), **kwargs)

    def _build_basetree(self, *args, **kwargs):
        self.leapfrogs += 1
        return super()._build_basetree(*args, **kwargs)

    def sample(self, params):
        self.leapfrogs = 0
        self.swapped = False
        state = super().sample(params)
        if self.exchange is not None:
            current = state['q'].detach().cpu().numpy()
            proposed = self.exchange(current)
            lp, grad = self.target(proposed)
            old_lp, _ = self.target(current)
            if np.log(float(torch.rand((), dtype=torch.float64))) < min(0., lp-old_lp):
                q = state['q'].new_tensor(proposed)
                state = {'q': q}
                self._cache(state, q.new_tensor(-lp), {'q': q.new_tensor(-grad)})
                self.swapped = True
        return state


def sample_nuts(target, starts, *, seed, warmup, draws, target_accept=.95,
                max_tree_depth=8, exchange=None):
    samples=[];details=[];counts=[];swaps=[];metrics=[]
    for chain, initial in enumerate(starts):
        pyro.set_rng_seed(seed+chain)
        kernel=RecordedNUTS(target, exchange, step_size=.05, adapt_step_size=True,
                            adapt_mass_matrix=True, full_mass=True,
                            target_accept_prob=target_accept, max_tree_depth=max_tree_depth)
        kernel.initial_params={'q':torch.tensor(initial,dtype=torch.float64)}
        kernel.setup(warmup)
        state=kernel.initial_params
        trace=[];nsteps=[];accepted_swaps=[]
        for iteration in range(warmup+draws):
            state=kernel.sample(state)
            if iteration>=warmup:
                trace.append(state['q'].detach().cpu().numpy().copy())
                nsteps.append(kernel.leapfrogs)
                accepted_swaps.append(kernel.swapped)
        diagnostic=kernel.diagnostics()
        details.append(dict(divergences=len(diagnostic['divergences']),
                            divergence_indices=list(diagnostic['divergences']),
                            acceptance_rate=float(diagnostic['acceptance rate']),
                            step_size=float(kernel.step_size),
                            tree_budget_reached=int(np.sum(np.asarray(nsteps)==2**max_tree_depth-1))))
        metrics.append(kernel.inverse_mass_matrix[('q',)].detach().cpu().numpy().copy())
        samples.append(trace);counts.append(nsteps);swaps.append(accepted_swaps)
        kernel.cleanup()
    return np.asarray(samples), dict(sampler='Pyro NUTS',pyro_version=pyro.__version__,
        chain_details=details,divergences=sum(d['divergences'] for d in details),
        acceptance=[d['acceptance_rate'] for d in details],
        tree_budget_reached=sum(d['tree_budget_reached'] for d in details),
        max_tree_depth=max_tree_depth,full_mass=True,
        tree_budget_note='Counts trajectories using all 2^max_tree_depth-1 leapfrog steps; conservative efficiency flag, not proof of nonconvergence.'), dict(
        leapfrog_steps=np.asarray(counts),label_swaps=np.asarray(swaps),inverse_mass_matrix=np.asarray(metrics))
