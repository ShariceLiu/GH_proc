Eight-model 1D Bayesian optimization with Matern-5/2
=================================================
Run from the project root:
  python -B bo_scripts/run_model_comparison_matern.py --seed 0 --steps 5

Objective: minimize -(x-1)^2*sin(3*x+5/x+1) on [5,10].
All eight models and MAP/NUTS/slice run by default (24 trajectories).
Five shared initial Latin hypercube points precede the BO steps.
GHP lambda=omega=1 and STP nu=5 remain fixed.

Output: bo_figure/eight_model_matern52_nuts_comparison/seed_000/
Continue to ten TOTAL BO steps using the same command with --steps 10.
Use --seed 1 for an independent run. --methods map runs only MAP.
Checkpoints, posterior draws, diagnostics, EI plots, observations.csv,
summary.csv and comparison.png are saved as in the SE runner.
Diagnostic markers: dot=pass, cross=fail, open circle=unavailable.

The standard Matern-5/2 replaces both residual and latent beta/mu kernels:
  r=sqrt(w)*abs(u-u'), u=(x-5)/5
  K=v*(1+sqrt(5)*r+5*r*r/3)*exp(-sqrt(5)*r).
The shared matern_bo implementation supplies predictions and gradients.
The original 1D EI search uses 1001 grid points plus local refinement,
excluding observations within 1e-5 in normalized coordinates.

Inference defaults and priors match MODEL_COMPARISON_README.txt:
2 chains, 256 warmup, 512 retained draws, 64 acquisition draws,
8 MAP starts, NUTS target acceptance .95 and max tree depth 8.
These are pilot budgets: inspect diagnostics before drawing conclusions.
MAP retains the existing fixed-function plug-in convention; MCMC integrates
latent function uncertainty. Thus the comparison changes more than just
the hyperparameter estimator. Output normalization uses initial data only.

Sampler settings/source changes require a new --output directory.
Existing SE and Branin experiments are unchanged.
Validation: python -B bo_scripts/test_model_comparison_matern.py
