# Experiment registry

This registry treats output folders, experiment.json, method.txt, and validation files as the execution record. Missing metadata is reported rather than invented.

## Comparability rule

Scores are directly comparable only when target units, preprocessing, context size, split, curve-sharing mode, fixed/learned mixing, inference type, and latent-versus-observed scoring target match.

## Simulated one-dimensional experiments

GH_proc.py simulates shared W, latent f, noisy y, and optional linear or GP beta (GH_proc.py:21-75). ST_proc.py provides an older Student-t counterpart. The 30-training/151-test HMC family is driven by hmc_single_function_seed_experiment.py, hmc_zero_mean_30_experiment.py, hmc_plugin_mu_30_experiment.py, hmc_plugin_beta_30_experiment.py, hmc_known_beta_30_experiment.py, hmc_fixed_mu_30_experiment.py, and map_fixed_function_30_experiment.py. Outputs under figure/single_function_30_hmc and seed6 preserve split, function reconstruction, diagnostics, and validation. Plug-in, MAP, and full Bayesian results answer different uncertainty questions.

## Multiple simulated functions

hmc_multiple_functions_experiment.py, hmc_independent_functions_30.py, and hmc_multiple_random_contexts.py test repeated curves with independent W values and shared or independent functions. figure/multiple_functions_ghp_beta contains per-function scores, paired comparisons, and prediction diagnostics. One recorded design used 30 training functions with 31 observations each and 20 test functions with five revealed observations; exact settings must be read from its method/configuration files before reuse.

## Airfoil

hmc_airfoil_five_splits.py and figure/airfoil_five_splits_hmc/experiment.json use 300 training rows, 1,203 test rows, five seeds 17026-17030, training-only standardization, and seven models: GP, TP+GP mean, GHP+GP mu, GHP+GP beta, and zero-mean GP/STP/GHP. HMC uses four chains, 1,000 warmup, 1,500 draws, target acceptance 0.95, with retry logic. The metadata warns that row splits overlap, so SD is split sensitivity rather than a standard error.

## Tecator spectra

tecator_shared_plugin_experiment.py, tecator_shared_plugin_five_splits.py, tecator_shared_mu_beta_experiment.py, and hmc_tecator_experiment.py treat spectra as repeated curves. The five-split family uses split seeds 24026-24030, GP/STP/GHP-mu/GHP-beta, shared/individual modes in related experiments, and 15/30 wavelength contexts. Metadata says training-only common scaling, no curve-wise normalization in the main shared run, fixed lambda=omega=1 and nu=5, and plug-in MAP theta/function estimates with fresh W integrated at test time.

## Gasoline spectra

gasoline_plugin_experiment.py and figure/gasoline_plugin_five_splits use 101 channels, five 40/20 splits (54026-54030), and 15/30 contexts. GP, STP, GHP-mu, and GHP-beta run with shared and individual functions. Preprocessing is training-only across-curve residual scaling without centering or per-curve normalization. Scores include per-curve, common-test, split, and aggregate CSVs.

## Phoneme spectra

phoneme_plugin_experiment.py and figure/phoneme_aa_plugin_five_splits select one aa segment per speaker from 60 fixed speakers, then make five speaker-disjoint 40/20 splits (74027-74031). Curves have 128 bins and contexts reveal 15 or 30 bins. GP/STP/GHP-mu/GHP-beta run in shared and individual modes. The power experiment is separate and uses no log transform during fitting.

## Hydraulic FS1

hydraulic_shared_plugin_experiment.py and hydraulic_independent_plugin_experiment.py use one flow sensor and 19 condition-matched stable cycles: 12 train, two gap, five test. Six readings are averaged into 100 points; contexts reveal 15 or 30 points. Metadata calls this a preliminary pilot. Shared and independent variants differ in function sharing and both score observed flow.

## Electricity MT_001

electricity_shared_plugin_experiment.py uses one customer, 40 chronological training days, five gap days, and 18 test days, each with 96 quarter-hour points. Incomplete, DST-adjusted, and all-zero days are excluded. Contexts reveal nested random sets of 15 or 30 points; this is scattered reconstruction, not next-day forecasting. Scaling is training-only residual scaling with no log transform, centering, or per-day normalization. electricity_independent_plugin_experiment.py estimates separate functions per curve. Chronological dependence is documented as a limitation.

## White wine and tabular

tabular_plugin_experiment.py, tabular_zero_plugin_experiment.py, and learned_mixing_tabular_plugin_experiment.py contain 300-row, 60%-training, and related white-wine workflows. The standard plug-in setup uses training-only standardization, identical-X groups in splitting, fixed GHP lambda=omega=1, fixed TP nu=5, learned ARD SE/noise parameters, and MAP followed by conditional function means.

figure/wine_400_train360_plugin/wine/experiment.json records 4,898 raw rows, 937 exact duplicates removed, a 400-row sample (seed 27026), and a 360/40 split by identical-X groups. It compares GP, TP+GP mean, GHP-mu, and GHP-beta with 24 starts, collapsed log-coordinate MAP, fixed mixing, and fixed-function prediction; only observed y is scored.

## Red wine HMC

red_wine_gp_tp_hmc.py and figure/red_wine_gp_tp_hmc_five_splits use seeds 27027-27031, 400 sampled rows per seed, exact duplicate removal, identical-X group splitting into 360/40, and training-only standardization of 11 inputs and target. GP uses one ARD SE; TP learns nu; W is integrated analytically. Verified aggregate scores from the saved CSVs are:

| Model | RMSE mean +/- SD | MSE mean +/- SD | pointwise NLPD mean +/- SD | coverage |
|---|---:|---:|---:|---:|
| GP | 0.58870 +/- 0.08265 | 0.35203 +/- 0.09702 | 0.90470 +/- 0.11465 | 0.955 |
| TP | 0.58859 +/- 0.08291 | 0.35194 +/- 0.09729 | 0.90463 +/- 0.11478 | 0.955 |
| zero-mean GHP | 0.58876 +/- 0.08291 | 0.35214 +/- 0.09734 | 0.90508 +/- 0.11488 | 0.955 |

The manifest explicitly says this is not a reproduction of the Student-t paper.

The single-seed full-Bayesian extensions GP+GP mean and GHP+GP beta use seed 27027 and the same 360/40 split:

| Model | MSE | RMSE | pointwise NLPD | coverage |
|---|---:|---:|---:|---:|
| GP | 0.32872 | 0.57335 | 0.89810 | 0.95 |
| TP | 0.32815 | 0.57284 | 0.89784 | 0.95 |
| zero-mean GHP | 0.32824 | 0.57292 | 0.89828 | 0.95 |
| GP + GP mean | 0.32042 | 0.56606 | 0.88722 | 0.95 |
| GHP + GP beta | 0.32129 | 0.56682 | 0.88865 | 0.95 |

These values are verified from the two seed-specific comparison.csv files and are not multi-seed evidence.

## Learned mixing and Bayesian optimisation

learned_mixing_1d_experiment.py, learned_mixing_airfoil_experiment.py, GH_learned_mixing.py, GH_learned_mixing_ard.py, and single_function_30_learned_mixing_seed5 infer mixing parameters in addition to kernel/noise. Their validation checks gradients, quadrature, mixture quantiles, and test exclusion. Keep them separate from fixed-mixing runs.

bo_scripts/ is a separate Bayesian-optimisation workstream with GP, beta-GP, Matérn, inferred-mixing, Branin, and PD1 experiments. Its outputs are in bo_figure and bo_data; those metrics are not regression scores.
