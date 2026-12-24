Branin with ARD Matern-5/2 covariance
====================================
Run from the project root:
  python -B bo_scripts/run_branin_matern.py --seed 0 --steps 5

Output: bo_figure/branin_2d_matern52_nuts_comparison/seed_000/
Continue with --steps 10 for ten TOTAL BO steps. Use --seed 1 for a new seed.
All eight models and MAP/NUTS/slice run by default. Options match run_branin.py.
Existing SE scripts and checkpoints are unchanged.

Kernel (on normalized inputs):
  r^2 = sum_j w_j (u_j-u'_j)^2, w_j = 1/ell_j^2
  k(u,u') = v (1 + sqrt(5) r + 5 r^2/3) exp(-sqrt(5) r)
This replaces both residual and latent beta/mu SE kernels. Independent
length scales are inferred for each input dimension and each component.
The diagonal observation-noise term and its W scaling are retained.

Shah, Wilson & Ghahramani (2014), section 5.2, names an ARD Matern-5/2
kernel plus diagonal noise. Printed equation (10) appears to omit the
quadratic term. This implementation uses standard Matern-5/2, including
5 r^2/3, checked against the general Bessel-function definition.
https://proceedings.mlr.press/v33/shah14.pdf
https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html

The Matérn smoothness is fixed at 5/2; it is unrelated to the STP's fixed
degrees of freedom nu=5. GHP lambda=omega=1 remain fixed. Initial points,
normalization, amplitude/length-scale priors, inference budgets and EI settings
match the SE pilot. The same length-scale prior is retained for comparison;
SE and Matern kernels do not have identical curvature at equal length scales.
This is a kernel comparison, not a full reproduction of the paper's protocol.

Per-step diagnostics, chains, observations, resumable checkpoints and
regret plots (dot=pass, cross=fail) are recorded as in the SE runner.
MAP still uses the previous fixed-function prediction convention.

Validation:
  python -B bo_scripts/test_branin_matern.py
Checks Branin minima, the kernel against its Bessel definition, all eight
posterior gradients, conditional predictions, and exact resumed versus
uninterrupted trajectories across all 24 model/method combinations.
