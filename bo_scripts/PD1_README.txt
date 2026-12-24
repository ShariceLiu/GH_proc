PD1 recorded-evaluation BO pilot (four numerical inputs)
======================================================
Preparation (already completed for the default task):
  python -B bo_scripts/prepare_pd1.py
Downloads the official ~240 MB archive once to bo_data/pd1, verifies its
published GCS MD5/ETag, and prepares the default task. No network training.
The archive README and CC-BY-4.0 LICENSE are retained alongside it.

Default task: Fashion-MNIST / simple CNN / batch size 256.
Task key: fashion_smpl_cnn,fashion_mnist,simple_cnn,simple_cnn,256
Prepared table: 1,862 unique configurations from 1,962 records.

Run all eight models x MAP/NUTS/slice, five initial queries plus five BO steps:
  python -B bo_scripts/run_pd1.py --seed 0 --steps 5
Explicit PowerShell interpreter:
  & 'C:/Users/95414/anaconda3/envs/venv/python.exe' -B bo_scripts/run_pd1.py --seed 0 --steps 5
Cheap MAP-only run:
  python -B bo_scripts/run_pd1.py --seed 0 --steps 5 --methods map
Continue to ten TOTAL steps using --steps 10; use --seed 1 for another seed.
Completed model/method steps are skipped automatically.

Outputs:
bo_figure/pd1_matern52_comparison/
  fashion_smpl_cnn_fashion_mnist_simple_cnn_simple_cnn_256/seed_000/
Includes experiment metadata, summary CSV, regret plots with diagnostic
markers, per-method observations, checkpoints, inference draws, diagnostics,
and acquisition scores for every remaining candidate. Acquisition plots use
candidate IDs as labels, not as a continuous spatial coordinate.

Inputs and objective
--------------------
The four dimensions are initial learning rate, momentum, learning-rate power,
and learning-rate decay_steps_factor. Batch size and network architecture are
fixed within the task, so neither adds a search dimension. We transform the
first two inputs as log(lr) and log(1-momentum). All four are then normalized
using candidate-coordinate ranges, without consulting outcomes.

BO chooses only among recorded configurations, not arbitrary points in [0,1]^4.
We use all four official phase/matching partitions, which the archive README
says can be combined. Duplicate input tuples retain the first record in
sorted archive-file/line order; no outcome-based selection of duplicates.
The objective minimizes best_valid/error_rate (best validation error observed
during the recorded training run), in raw [0,1] units. This is not held-out
test error and is not HyperBO's log-error transformation. Non-done or invalid
error trials remain in the table with a declared error=1 penalty (258 here).
This failure policy is part of our pilot protocol, not an exact replication
of the original paper's preprocessing. Invalid input rows are counted and
omitted; there are none in the default task.

Only selected outcomes are passed to the BO surrogate. Candidate selection
receives inputs and queried IDs, never the remaining outcomes. The full-table
minimum is used solely for regret scoring. It is not the continuous global
minimum. This is deterministic offline replay of recorded, potentially noisy
training measurements; no fresh training noise is simulated.

Five unique initial IDs are sampled uniformly and shared across all models
and methods for a seed. Outcome scaling uses only those initial observations
and is frozen thereafter; constant initial outcomes use unit scale.
All eight models use ARD Matern-5/2 with four weights per kernel and the same
priors as the Branin pilot. GHP lambda=omega=1 and STP nu=5 remain fixed.
MAP retains fixed latent-function prediction; NUTS/slice retain latent GP
uncertainty. Default MCMC: 2 chains, 256 warmup, 512 retained draws per chain,
target acceptance .95, maximum NUTS tree depth 8, up to 64 EI draws.
EI is scored on all unqueried candidates in chunks of 256 for modest memory.
No GP is fitted to the whole candidate table.

Source/data/settings changes require a new output folder. Checkpoints store
candidate IDs, outcomes, chain endpoints and per-step seeds for exact resume.
Data checksums and provenance are recorded in metadata.json and experiment.json.
Do not regenerate prepared data during an existing run.

Other tasks: see bo_data/pd1/tasks.json, then prepare with --task 'EXACT_KEY'.
Pass the resulting prepared folder to run_pd1.py --data PATH. Different tasks
receive separate output subfolders automatically.

Validation:
  python -B bo_scripts/test_pd1.py
Checks all eight four-dimensional posterior gradients, chunk-independent EI
selection and exclusion of observed candidates, real table consistency, and
exact two-step versus resumed continuation for GP-zero, varying-beta GHP and
GP-mean STP under all three inference methods. Test chains are deliberately
short; these checks do not certify posterior convergence.

Sources:
https://github.com/google-research/hyperbo
https://www.jmlr.org/papers/volume25/23-0269/23-0269.pdf
Wang et al. (2024), Pre-trained Gaussian Processes for Bayesian Optimization,
JMLR 25(212):1-83. PD1 data are licensed CC-BY-4.0.
