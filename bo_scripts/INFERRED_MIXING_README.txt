1D Matern-5/2 BO with inferred mixing-distribution parameters
==========================================================
Run from the project root:
  python -B bo_scripts/run_model_comparison_matern_inferred_mixing.py --seed 0 --steps 5

Objective: minimize -(x-1)^2*sin(3*x+5/x+1) on [5,10].
All eight models and MAP/NUTS/slice run by default.
Output: bo_figure/eight_model_matern52_inferred_mixing_comparison/seed_000/
--steps 10 resumes to ten TOTAL BO steps. --seed 1 starts another seed.
--models and --methods select subsets as in the fixed-mixing runner.
Existing fixed-mixing experiments cannot be resumed with this model.

GHP: W~GIG(lambda,chi=omega,psi=omega).
  p(W)=W^(lambda-1)*exp[-omega*(W+1/W)/2]/[2*K_lambda(omega)].
  Infer lambda on the real line and eta=log(omega), with independent priors:
  lambda~Normal(1,2^2), eta~Normal(0,1).
  This retains the chi=psi convention; it does not infer a separate scale.
STP: W~InverseGamma(nu/2,(nu-2)/2), with mean W=1.
  Infer eta=log(nu-2)~Normal(log(3),1), so nu=2+exp(eta)>2.
GP: unchanged, W=1, with no added mixing parameters.
These proper priors are experiment choices, not estimates from the data.
One function may identify mixing parameters weakly; inspect sensitivity
to these priors and the saved sampling diagnostics.

MAP estimates the joint mode in the declared sampling coordinates.
NUTS and slice jointly sample the added parameters with W and kernel terms.
Log-coordinate priors are defined directly on those coordinates; no extra
Jacobian is added for omega or nu. The log-W density includes its Jacobian.
The GIG normalizing constant depends on lambda/omega and is retained.
Bessel argument gradients use a recurrence; the order gradient uses a
symmetric five-point finite difference of log-scaled Bessel K (step
1e-4*max(1,abs(lambda))). Other target gradients are analytic.

EI uses the inferred parameters for each posterior draw (or the MAP point),
including conditional W quadrature for constant/zero models and MAP.
The existing MAP latent-function plug-in convention remains in effect.
Kernel, initialization, normalization and sampler budgets match the fixed
1D Matern experiment; both residual and latent kernels are Matern-5/2.

Each step saves mixing_parameters.json (mean, median, 5th/95th percentiles
on the original parameter scale), plus full draws in inference.npz.
MAP summaries contain one point and are not uncertainty intervals.
NPZ names retain log_omega/log_nu_minus_2 to label stored coordinates.
Diagnostics include the additional coordinates. Checkpoints include them.
Settings/source changes require a different --output directory.

Numerical validation (no BO or MCMC run):
  python -B bo_scripts/test_matern_inferred_mixing.py
Checks target densities against SciPy distributions, all eight gradients,
and EI agreement with the fixed model at lambda=omega=1 and nu=5.
