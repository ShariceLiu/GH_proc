# Model registry

This registry records the mathematical models in the repository and separates verified implementation facts from audit interpretation. References use file and approximate line numbers.

## Common hierarchy

The newer GHP code uses

\[
f\mid W,\beta,\mu\sim{\cal N}(\mu+W\beta,WK),\qquad
y\mid f,W\sim{\cal N}(f,WkI).
\]

The GIG convention in the analytical code is \(p(W)\propto W^{\lambda-1}\exp[-(\chi/W+\psi W)/2]\). Many experiment manifests use the shorthand lambda=omega=1 and set \(\chi=\psi=\omega\). This naming is not globally uniform and is an audit flag.

## GP

Formulation: \(f\sim{\cal GP}(0,K_\theta)\), \(y=f+\epsilon\), \(\epsilon\sim{\cal N}(0,kI)\). Thus \(y\sim{\cal N}(0,K_\theta+kI)\) after the experiment's centering/intercept convention.

Implementation: GP_TP_hmc.py:3-13,40-104,165-201 is the general GP/TP baseline. GH_zero_mean_hmc.py:3-6,28-37,84-258 supplies the single-SE zero-mean baseline used by 1-D and airfoil runs. The red-wine manifest says its GP uses one ARD SE, while GP_TP_hmc.py also supports a two-SE kernel.

Priors/inference: recent HMC runs use independent Normal priors on log variance, log noise, and log inverse squared length scales. GH_proc_w_betaprior_hmc.py:96-220 implements ordinary Metropolis-corrected HMC, not NUTS. Prediction is Gaussian conditional on each draw and averaged over hyperparameter draws.

Status: current baseline in recent HMC and plug-in experiments; GH_proc.py is an earlier exploratory implementation.

## Standard Student-t process

Formulation: \(W\sim IG(\nu/2,(\nu-2)/2)\), \(f\mid W\sim{\cal GP}(0,WK_\theta)\), and observation noise is scaled by W as well. GP_TP_hmc.py:4-16 states this convention.

Inference: the red-wine HMC family uses \(\log(\nu-2)\sim N(\log3,1)\); many repeated-curve plug-in experiments fix \(\nu=5\). GP_TP_hmc.py:106-161 samples kernel parameters and :165-199 integrates W analytically.

Prediction: \(W\mid y\) is inverse-gamma with shape \((\nu+n)/2\), and the predictive Student-t has \(\nu+n\) degrees of freedom. With many observations it can resemble GP.

Variant: GH_proc_joint_hmc.py:4-16,64-155 defines tp_mu_gp, an independent GP mean plus a Student-t residual. This is not the zero-mean standard TP.

Status: current baseline in recent comparisons. ST_proc.py:16-250 is an older hand-written implementation.

## Zero-mean GHP

Set \(\mu=\beta=0\):

\[
y\mid W,\theta\sim{\cal N}(0,W(K_\theta+kI)),\qquad
W\sim GIG(\lambda,\chi,\psi).
\]

GH_zero_mean_hmc.py:3-18 documents this model. It is symmetric around the selected mean. Latent functions and W are integrated analytically or by one-dimensional quadrature; HMC samples kernel/noise logs. red_wine_ghp_zero_hmc.py fixes lambda=omega=1 and uses one ARD SE. GH_fixed_function.py:67-117,216-298 contains stable GH densities, moments, quantiles, and quadrature checks.

Status: current controlled baseline in red-wine, 1-D, airfoil, and tabular families.

## GHP with GP beta

\(\beta\sim{\cal GP}(0,\Sigma_\phi)\), independently of W. With \(\mu=0\), integrating beta gives

\[
y\mid W,\theta,\phi\sim{\cal N}\left(0,W(K_\theta+kI)+W^2\Sigma_\phi\right).
\]

The simulator/hierarchy is verified in GH_proc_w_betaprior.py:54-70,93-110. GH_proc_w_betaprior.py:197-284 integrates W by quadrature in \(t=\log W\), including \(dW=e^t dt\). GH_proc_w_betaprior_hmc.py:1-16 integrates beta, f, and W for the likelihood. GH_proc_joint_hmc.py:64-221 samples W explicitly using effective coordinates such as \(\log(Wv_0)\) and \(\log(W^2v_\beta)\).

Prediction mixes conditional Gaussians over W and hyperparameter draws. GH_fixed_function.py:124-239 handles fixed-function prediction. red_wine_gp_skewness_hmc.py is the recent collapsed GP-beta experiment.

Limitation: a zero-mean Gaussian beta prior becomes symmetric after beta is integrated out. It retains the W-squared covariance coupling but does not impose a common nonzero skew direction.

Status: current experimental infrastructure; early GH_proc.py/GH_proc_w_betaprior.py demonstrations are historical/simple variants.

## GHP with GP mu

\(\mu\sim{\cal GP}(\mu_0,M_\phi)\), independently of W, with \(\beta=0\):

\[
y\mid W\sim{\cal N}(\mu_0,M_\phi+W(K_\theta+kI)).
\]

GH_proc_mu_prior.py:1-6,17-109 implements this model. GH_proc_mu_prior.py:55-160 integrates W by quadrature and computes conditional Gaussian moments. GH_proc_joint_hmc.py has a mu_gp HMC variant. Plug-in workflows estimate a conditional mu-hat, hold it fixed for prediction, and retain fresh test-curve W uncertainty.

Status: current comparison/plug-in variant; the original module is a fixed-hyperparameter analytical foundation.

## Fixed-function and learned-mixing variants

GH_fixed_function.py is the common prediction layer when mu or beta is supplied. GH_zero_mean_hmc.py:28-38,222-258 defines known-beta, plug-in-beta, fixed-mu, GP plug-in-mu, STP plug-in-mu, and GHP plug-in-mu variants. These are not full Bayesian function inference: a supplied/estimated function is fixed while residual and W uncertainty may remain.

GH_learned_mixing.py and GH_learned_mixing_ard.py learn GIG parameters or Student-t nu along with one or two SE kernels. They integrate Gaussian latent functions analytically and W by quadrature (GH_learned_mixing.py:1-19,62-182; GH_learned_mixing_ard.py:1-15,18-124). These are experimental because mixing parameters can be weakly identified from one curve and two SE components may exchange labels.

| Variant | Status evidence | Main files | Main limitation |
|---|---|---|---|
| GP | Current baseline | GP_TP_hmc.py, GH_zero_mean_hmc.py | Kernel/mean conventions vary |
| Standard TP | Current baseline | GP_TP_hmc.py | Approaches GP with many observations |
| Zero-mean GHP | Current controlled baseline | GH_zero_mean_hmc.py and red-wine driver | Symmetric; GIG often fixed |
| GHP + GP beta | Current experimental | GH_proc_w_betaprior files, GH_proc_joint_hmc.py | Beta/W/kernel confounding |
| GHP + GP mu | Current comparison variant | GH_proc_mu_prior.py, GH_proc_joint_hmc.py | Mean/residual decomposition is not unique |
| Learned mixing | Experimental | GH_learned_mixing files | Weak mixing-parameter identification |
