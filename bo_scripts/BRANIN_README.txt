Branin 2D BO comparison
======================

From the repository root with the project's Python environment active:
  python -B bo_scripts/run_branin.py --seed 0 --steps 5

Explicit PowerShell command for this machine:
  & 'C:/Users/95414/anaconda3/envs/venv/python.exe' -B bo_scripts/run_branin.py --seed 0 --steps 5

Default: all eight models x MAP, NUTS, slice; 5 shared Latin-hypercube
initial observations plus 5 BO observations per trajectory.
Outputs: bo_figure/branin_2d_nuts_comparison/seed_000/<model>/<method>/

Continue to 10 TOTAL BO steps (not 10 additional steps):
  python -B bo_scripts/run_branin.py --seed 0 --steps 10
Another independent seed:
  python -B bo_scripts/run_branin.py --seed 1 --steps 5
Run only MAP first, then use the full command to fill in the other methods:
  python -B bo_scripts/run_branin.py --seed 0 --steps 5 --methods map

Models: ghp_const_beta, ghp_beta_gp, ghp_mu_gp, gp_mu_gp, stp_mu_gp,
        gp_zero, stp_zero, ghp_zero.
Use --models and --methods to select subsets. Completed trajectories are skipped.

Design
------
Standard noiseless Branin is minimized on [-5,10] x [0,15]. It has three
global minimizers, with f*=5/(4*pi). Source:
https://www.sfu.ca/~ssurjano/branin.html
Inputs are internally mapped to [0,1]^2. Outputs are standardized using
only the five initial observations, with scaling held fixed thereafter.
The known minimum is used only for regret scoring; objective heatmaps are
for visualization, not available to inference or acquisition optimization.

All kernels are ARD squared exponential: separate inverse length-squared
parameters for each dimension, with independent Normal log priors of SD 2.
Residual amplitude prior median .5; residual weights (25,25); noise 1e-4.
For latent beta/mu GPs: amplitude .5 and weights (6.25,6.25).
GHP uses fixed lambda=omega=1; STP uses fixed nu=5, W~IG(2.5,1.5).
Signal and observation noise share W. GP fixes W=1. No objective noise is added.
Constant-beta GHP also infers scalar mu. Other zero-mean statements refer
to centered outputs. GP-mean STP has an independent GP mean plus a t residual.

MAP retains the existing pilot convention: joint parameter mode followed by
fixed latent-function prediction and conditional W integration. NUTS/slice
integrate latent beta/mu GP uncertainty analytically and sample parameters/W.
Thus MAP versus MCMC also changes treatment of latent-function uncertainty.
This is not an exact replication of the paper's Matern-kernel experiment.

EI uses 96-node W quadrature where needed, at most 64 posterior draws,
a 41x41 grid and 8 bounded local refinements; duplicate inputs are excluded.
NUTS adapts step size and a dense mass matrix during warmup and chooses
trajectory lengths dynamically (default --max-tree-depth 8). Defaults: 2 chains, 256 warmup, 512 draws.
Review per-step diagnostics before interpreting MCMC comparisons. A five-step
run is an initial pilot, not sufficient evidence of a model ranking.

Recorded results and continuation
--------------------------------
experiment.json records objective, priors, source hashes, initial observations,
and inference/acquisition settings. Each model/method has checkpoint.json,
observations.csv, and step_NNN folders containing chains, acquisition values,
diagnostics, selections/timing, and a 2D objective/EI plot. Seed-level summary.csv
and comparison.png report simple regret and timing. Chain endpoint checkpoints
and per-update deterministic seeds permit exact continuation; warmup is repeated
at each BO update. A crash before checkpoint commit reruns the pending update.
Changed source or inference/acquisition settings require a new --output folder.
The shared eight-model 1D runner also uses NUTS. Existing experiment results
are retained; old HMC checkpoints cannot be resumed as NUTS checkpoints.

Validation:
  python -B bo_scripts/test_branin.py
Checks known minima, all analytic ARD gradients, 1D equivalence, 2D conditional
moments, and exact 1+1 versus 2-step continuation across all 24 combinations.
Continuation checks use deliberately short chains and temporary output folders;
they validate functionality, not posterior convergence.

Slice sampling retains width=1 in sampling coordinates and a 64-interval
stepping-out budget. Bracket expansion/shrinkage adapts each move, but warmup
and sample counts still need to be chosen and mixing checked.

NUTS saves final step sizes, divergences, trajectory leapfrog counts, adapted
inverse mass matrices and kernel-label moves. diagnostics_ok also requires
no trajectories exhausting the full tree budget (a conservative efficiency
flag). Warmup length and retained sample count are still user-specified.
The --methods hmc spelling is accepted as an alias, but results are labelled nuts.
