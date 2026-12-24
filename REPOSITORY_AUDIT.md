# Repository audit

This is a static audit of source, tests, manifests, and saved outputs. No existing file was moved, renamed, deleted, refactored, or rerun. **Verified** means directly observed. **Inference** is labelled as such.

## Executive assessment

The repository has broad model and dataset coverage and many useful validation artifacts. The main risk for autonomous research is coexistence of several generations of implementations with different parameterizations, preprocessing, split designs, mean conventions, and uncertainty treatments. A future agent must follow the importing experiment script and saved manifest rather than infer semantics from filenames.

## Strengths

- Recent folders store source hashes, split seeds, train/test sizes, preprocessing, priors, model names, and outputs. Examples include the red-wine, phoneme, electricity, and hydraulic experiment manifests.
- Tests cover gradients, independent likelihood evaluations, conditional formulas, quadrature/mixture quantiles, CRPS, and saved-result checks. Representative files are test_red_wine_gp_mean.py, test_red_wine_gp_skewness.py, test_red_wine_ghp_zero.py, test_gp_tp_hmc.py, test_fixed_function_prediction.py, and test_predictive_crps.py.
- HMC diagnostics are implemented in GH_proc_w_betaprior_hmc.py:58-94,96-220 and recent folders save reports or diagnostic CSVs.
- Validators often check source hashes, training-only preprocessing, exact split reuse, test exclusion, and plug-in reconstruction from training y only.

## Duplicate and overlapping implementations

GH_proc.py is an early simulation/regression/HMC module (GH_proc.py:21-425). GH_proc_w_betaprior.py is the main analytical beta-prior module (GH_proc_w_betaprior.py:54-284). GH_proc_w_betaprior_hmc.py, GH_proc_joint_hmc.py, GH_zero_mean_hmc.py, and GH_zero_tabular_bayes.py implement overlapping HMC workflows with different latent-variable choices and coordinates. GH_learned_mixing.py and GH_learned_mixing_ard.py overlap as learned-mixing MAP implementations. GP_TP_hmc.py is a general baseline library while red_wine_gp_tp_hmc.py has a dataset-specific Posterior.

Verified implication: similarly named files do not imply the same likelihood or parameter order. The driver and manifest are required to identify the actual model.

## Mathematical inconsistencies

1. **GIG naming.** GH_fixed_function.py:1-5 defines lambda, chi, psi, while manifests often say lambda=omega=1 and use omega in a symmetric chi=psi role. There is no repository-wide public convention distinguishing one omega from two equal parameters.
2. **Student-t variants.** GP_TP_hmc.py:4-9 is the standard zero-mean covariance-scaled TP. GH_proc_joint_hmc.py:6-7,69-73 also defines tp_mu_gp, an independent GP mean plus TP residual.
3. **GP kernel count.** GP_TP_hmc.py supports two SE kernels, but the red-wine manifest says one ARD SE. Some tabular models use residual plus independent mu/beta ARD SE components.
4. **Beta versus mu.** Beta contributes \(W^2\Sigma_\beta\), while mu contributes \(M\) independently of W (GH_proc_w_betaprior.py:64-70; GH_proc_mu_prior.py:1-6). They can have similar fixed-W covariance explanations after rescaling, but differ in hierarchy and predictive W coupling.
5. **Effective coordinates.** GH_proc_joint_hmc.py:8-13,42-60,118-130 includes the log-W Jacobian in effective coordinates; GH_zero_mean_hmc.py:16-20 states that its log-coordinate linear transform has determinant one. Older optimizers do not necessarily share these conventions.

## Evaluation inconsistencies

- Some experiments score latent f; others score noisy observed y; many real-data runs can score only y.
- NLPD units differ across wine quality, kW, litres/minute, log-periodogram, spectral power, and absorbance.
- Preprocessing differs: standardization, residual scaling without centering, no transform, log-periodogram, and exponentiated power.
- Context designs differ: full observation, scattered 15/30 points, chronological blocks, and gap-based tests.
- Aggregation differs: pooled RMSE versus per-curve averages, and mean/sample SD versus single-seed values.
- Function sharing differs: shared mu/beta, independent functions, and one-function tabular regression.
- Mixing differs: fixed lambda/omega/nu in many plug-in runs versus learned mixing in dedicated experiments.

## Missing tests and validation

- No single repository-wide test command, pinned environment, or CI configuration is visible.
- Validation files use multiple schemas: passed, validation_passed, and all_checks_passed.
- Older GH_proc.py, ST_proc.py, and some loaders have less direct coverage.
- Limited tests cover two-SE label switching, beta/mu equivalence, GIG convention consistency, and extreme W tails across all variants.
- No central check verifies every comparison.tex table against its CSV/JSON source.
- No property-based suite spans dimensions, ill-conditioned kernels, and extreme mixing parameters.

## Reproducibility issues

1. No single dependency lockfile or canonical environment is visible.
2. Seeds are distributed; some results are single-seed and others five-split.
3. Metadata contains absolute Windows paths; hashes help but a portable resolver is needed.
4. figure/ contains plots, NPZ draws, logs, CSVs, and duplicate summaries without canonical/scratch metadata.
5. No manifest links every output directory to an exact script version or git revision.
6. HMC checkpointing differs between generations.
7. Older cached data do not always carry source hashes or preprocessing manifests.

## Historical versus obsolete

No file is declared obsolete merely because it is old. GH_proc.py, ST_proc.py, and early fixed-hyperparameter analytical modules appear historical or exploratory because they lack the newer manifest/validation pattern; they may still support derivations or tests. bo_scripts is a separate workstream, not obsolete regression code. Scratch copies, logs, and NPZ files should be classified only after confirming their role.

## Ambiguities requiring confirmation

1. Which implementation is canonical for future GHP beta experiments: GH_proc_w_betaprior_hmc.py, GH_proc_joint_hmc.py, or dataset-specific drivers?
2. Should future GIG APIs expose independent chi, psi, or preserve the symmetric omega shorthand?
3. Is the canonical TP baseline zero-mean one-SE, two-SE, or TP plus independent GP mean?
4. Should autonomous comparisons require latent f scores when available, observed y scores, or both?
5. Are single-seed folders exploratory only or registered benchmark cases?
6. Which data sources may be downloaded automatically and which source hashes are immutable?

## Recommended improvements

These are recommendations only and are not implemented here.

1. Add a model schema with exact density, parameter order, coordinate system, priors, and predictive target.
2. Add a run-manifest schema requiring source/script hashes, environment versions, seeds, split indices, preprocessing, metrics, and validation status.
3. Add a lightweight canonical runner layer that imports existing implementations without refactoring them.
4. Add comparability checks that reject mismatched units, contexts, sharing modes, or inference types.
5. Pin dependencies and add CI for the fast numerical test suite.
6. Add tests for GIG conventions, TP parameterization, beta/mu scaling, two-kernel label symmetry, and quadrature tails.
7. Store source-relative paths alongside hashes.
8. Mark canonical results and scratch outputs in metadata without deleting historical artifacts.
9. Verify LaTeX tables against CSV/JSON score sources.
10. Keep a decision log for changes to fixed mixing, priors, preprocessing, and scoring.
