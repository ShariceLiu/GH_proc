# Project structure

This repository contains experiments comparing Gaussian processes (GPs), Student-t processes (STPs), and generalized hyperbolic processes (GHPs), together with simulation, inference, validation, and plotting code.

## Main areas

```text
GH_proc/
├── GH_*.py, GP_TP_hmc.py, ST_proc.py       Core process definitions and inference
├── hmc_*.py                                Full Bayesian/HMC experiments
├── *_plugin_experiment.py                  Plug-in or MAP regression experiments
├── *_experiment.py                         Dataset-specific experiment drivers
├── validate_*.py                           Checks for saved results and metrics
├── test_*.py                               Unit and numerical tests
├── data/                                   Input datasets and cached data
├── figure/                                 Experiment outputs and plots
├── tools/                                  Shared utility code
├── bo_scripts/, bo_data/, bo_figure/       Bayesian-optimisation experiments
└── ref/                                   Reference material, including the STP paper
```

## Core model and inference files

- `GH_proc.py`, `GH_proc_w_betaprior.py`, and `GH_proc_mu_prior.py` contain the original GHP formulations and variants with GP priors on `beta` or `mu`.
- `GH_proc_w_betaprior_hmc.py`, `GH_proc_joint_hmc.py`, and `GH_multiple_hmc.py` contain HMC implementations for GHP models.
- `GH_fixed_function.py` contains conditional and predictive calculations when a function such as `beta` or `mu` is fixed.
- `GH_zero_mean_hmc.py` and `GH_zero_tabular_bayes.py` implement zero-mean GHP baselines.
- `GP_TP_hmc.py` and `ST_proc.py` implement the GP and Student-t process comparisons.
- `GH_learned_mixing.py`, `GH_learned_mixing_ard.py`, and the `GH_*map.py` files cover learned mixing parameters and MAP variants.

The usual workflow is: construct a likelihood, place priors on log hyperparameters, optimize or sample the posterior, condition on observed points, and score predictions with RMSE, NLPD, CRPS, and coverage.

## Experiment drivers

The root-level drivers are grouped by experiment rather than by model. Important groups include:

- `hmc_1d_split_experiments.py`, `hmc_single_function_seed_experiment.py`, and `hmc_beta_mu_1d_experiment.py`: simulated one-dimensional comparisons.
- `hmc_multiple_functions_experiment.py`, `hmc_independent_functions_30.py`, and `hmc_multiple_random_contexts.py`: repeated-function experiments with shared or independent `mu`/`beta` functions.
- `hmc_airfoil_*.py`, `learned_mixing_airfoil_experiment.py`, and `validate_airfoil_*.py`: airfoil regression.
- `tecator_*.py`, `phoneme_*.py`, `hydraulic_*.py`, `electricity_*.py`, and `gasoline_*.py`: repeated-curve real-data experiments.
- `red_wine_*.py` and `wine_*.py`: tabular red-wine experiments, including GP, TP, zero-mean GHP, GP-mean, and GP-beta/skewness variants.
- `tabular_*.py`, `fit_beta_prior_experiment.py`, and `learned_mixing_tabular_plugin_experiment.py`: generic tabular and plug-in workflows.

Files beginning with `validate_` generally do not fit a new model. They load an experiment folder, recompute scores or consistency checks, and write a validation report.

## Data

`data/` contains source data and small cached datasets. The subdirectories are:

- `data/real_datasets/`: downloaded or prepared real datasets such as wine, airfoil, Tecator, electricity, hydraulic, phoneme, and gasoline data.
- `data/simu/`: simulated data used by the early GHP and GP experiments.
- `data/pd1/`: data for the Bayesian-optimisation experiments.

Some scripts also store compact `.npz` snapshots in the repository root or inside an experiment folder. These snapshots preserve a particular train/test split and its training-only scaling, so a result can be reproduced without reloading the source data.

## Results in `figure/`

Each subdirectory normally corresponds to one completed experiment. Common contents are:

- `experiment.json` or `method.txt`: model definition, preprocessing, seeds, and inference settings.
- `scores.json`, `scores.csv`, or `per_split_scores.csv`: numerical evaluation results.
- `predictions.npz`: predictive means, variances, intervals, and test truths.
- `parameters.csv`: posterior or fitted hyperparameter summaries.
- `comparison.tex`: a LaTeX table ready for a report or paper.
- `regression.pdf`/`.png`: regression plots and uncertainty bands.
- `posterior.npz`, `sampling_report.json`, or `sampling_diagnostics.csv`: HMC draws and convergence diagnostics.

The most recent families include `red_wine_gp_tp_hmc_five_splits`, `red_wine_ghp_zero_hmc_five_splits`, `red_wine_gp_mean_hmc_seed27027`, and `red_wine_gp_skewness_hmc_seed27027`. The latter two are single-seed comparisons that add a second GP component as a mean function or as the GHP skewness function `beta`.

## Tests and utilities

The `test_*.py` files check analytic gradients, likelihood normalization, conditional Gaussian formulas, HMC helpers, predictive scoring, and saved-result consistency. Run a focused test with, for example:

```powershell
python -m unittest test_red_wine_gp_mean.py
```

`tools/` contains shared numerical and plotting helpers. `predictive_crps.py` and the two `score_*crps.py` files implement predictive scoring. `load_real_datasets.py` and the `load_*` scripts handle dataset loading and preparation.

## Bayesian optimisation

`bo_scripts/` is a separate workstream. It contains GP and beta-GP Bayesian-optimisation models, samplers, experiment runners, diagnostics, and README files. Its generated plots and data are kept in `bo_figure/` and `bo_data/` rather than `figure/` and `data/`.

## Practical navigation

For a new regression experiment, start with the closest dataset-specific driver, then inspect the imported process module and its matching `validate_*.py` script. Treat the corresponding folder under `figure/` as the record of the run. The root contains several historical versions of experiments, so the output folder and its `experiment.json` are the authoritative description of what was actually run.
