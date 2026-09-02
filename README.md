# Black-Box Optimisation Capstone Project
## Imperial College London


## NON-TECHNICAL EXPLANATION OF MY PROJECT

Imagine trying to find the highest point in a mountain range while blindfolded. Each week you can take one step and feel the elevation under your feet — but you never see the map. This project builds a system that learns from every step, remembering where the ground rose before and choosing its next step intelligently to maximise the chance of reaching the summit. Over thirteen weeks, this system was applied to eight such "mountains" - unknown mathematical functions of increasing complexity - submitting one query per function per week and adapting its search strategy based on each result received.


## DATA

The dataset consists of two components. The first is initial data provided by the Imperial College London: eight sets of initial input / output observations, ranging from 10 points in 2D (Functions 1 and 2) up to 40 points in 8D (Function 8). These are synthetic black-box functions whose equations are entirely unknown; only inputs and outputs are observable. The second component is thirteen weeks of weekly query data collected by the author: one new input / output pair per function per week, accumulated across the project duration and embedded in each weekly script via a 'NEW_DATA' dictionary.

All initial data files are stored as '.npy' arrays ('initial_inputs_fN.npy', 'initial_outputs_fN.npy') and loaded via NumPy. The full dataset across all eight functions totals between 23 and 54 observations per function by project completion. Known data quality issues include duplicate submissions for Functions 4, 5, and 6 (flagged in code), which contributed no new information to those datasets.

The synthetic functions were provided as part of the Imperial College London Machine Learning programme Stage 2 capstone project and are the intellectual property of the programme providers.


## MODEL

The core model is a Gaussian Process (GP) regressor with a Matérn-2.5 kernel, implemented via 'sklearn.gaussian_process.GaussianProcessRegressor'. The GP acts as a surrogate model: it is fitted to all available observations at each round and used to predict the likely output across the entire input space, along with an associated uncertainty estimate at every point.

The Matérn-2.5 kernel was chosen over alternatives (such as the RBF / squared exponential kernel) because it assumes the underlying function is smooth but not infinitely differentiable, a more realistic assumption for real-world black-box functions. The RBF kernel's assumption of infinite smoothness tends to produce overconfident surface estimates with sparse data, which is precisely the regime this project operates in throughout.

Inputs are standardised using 'sklearn.preprocessing.StandardScaler' before GP fitting to ensure numerical stability across dimensions with differing scales. Kernel hyperparameters (length scale and amplitude) are optimised automatically by maximising the marginal likelihood, with five random restarts to avoid local optima in the optimisation surface.

For Function 1 specifically, outputs spanning approximately 120 orders of magnitude (1e-124 to 1e-3) caused the GP to see a completely flat surface in raw scale. A log transform is applied to F1 outputs before GP fitting — positive values map to log(y), negative values receive a penalty of min(log y) - 50; converting numerical underflow into a learnable gradient while keeping all suggested points in the original input space.

Three acquisition functions are computed at each round and compared before a query point is selected:

- UCB (Upper Confidence Bound): 'μ + κσ' — directly trades off predicted mean (exploitation) against predicted uncertainty (exploration) via κ
- EI (Expected Improvement): (μ - f* - ξ)·Φ(Z) + σ·φ(Z) — rewards candidates likely to beat the current best by a meaningful margin
- PI (Probability of Improvement): Φ((μ - f* - ξ)/σ)` — the most exploitative of the three; asks only whether any improvement over the current best is probable

All three are scored over 10,000 random candidates drawn uniformly from [0, 1]^d. The highest-scoring candidate for each acquisition function is reported, and one is selected for submission based on the weekly strategy.


## HYPERPARAMETER OPTIMISATION

Two hyperparameters govern the exploration-exploitation balance and are tuned manually on a per-function, per-week basis:

**κ (kappa) — UCB exploration weight**
Controls the weight given to GP uncertainty relative to GP mean prediction. Low κ (0.2–0.5) produces near-pure exploitation, following the GP mean toward the predicted optimum. High κ (3.0–4.0) prioritises uncertain regions, functioning as an escape mechanism from local maxima. κ is set based on the ratio of observed data points to input dimensionality, and updated each week according to three rules: reduce κ when a new best output is found; maintain κ when results are steady; spike κ to 4.0 when GP uncertainty is low but outputs have not improved for two or more consecutive weeks (local maximum escape).

**ξ (xi) — EI/PI improvement threshold**
Controls how large an improvement over the current best is required before a candidate scores highly under EI or PI. ξ=0.0 means any improvement counts (pure exploitation); ξ=0.1 or higher requires a substantial improvement, pushing suggestions toward uncertain regions. ξ is set in parallel with κ and follows the same directional logic: tighten when exploiting a known good region, widen when escaping stagnation.

By the final rounds, per-function parameters ranged from κ=0.2, ξ=0.001 (F3, F7 — hard exploitation of confirmed peak regions) to κ=4.0, ξ=0.15 (applied to F4 and F5 during the week 6 escape). GP kernel hyperparameters (length scale: bounds [1e-2, 10.0]; amplitude: bounds [1e-3, 1e3]) are optimised automatically via marginal likelihood maximisation at each round.


## RESULTS

Seven of eight functions improved on their initial dataset best output across thirteen rounds:

| Function | Dim | Initial Best | Final Best | Improvement |
|---|---|---|---|---|
| F1 | 2D | `7.71e-16` | `7.71e-16` | No improvement |
| F2 | 2D | `0.611` | `0.699` | +14% |
| F3 | 3D | `-0.035` | `-0.017` | +51% |
| F4 | 4D | `-4.03` | `0.368` | Sign flip |
| F5 | 4D | `1,089` | `5,947` | +446% |
| F6 | 5D | `-0.714` | `-0.237` | +67% |
| F7 | 6D | `1.365` | `2.360` | +73% |
| F8 | 8D | `9.60` | `9.945` | +4% |

The most instructive result was F7, where three weeks of manual perturbation around the initial best (1.365) failed to improve on it, but a single switch to GP exploitation immediately returned 2.084 — demonstrating that the GP's global candidate sampling outperforms human local intuition once sufficient data has accumulated. F5 showed the largest absolute improvement (+446%), driven by the discovery in week 3 that keeping dimensions 2–4 close to 1.0 consistently produced high outputs.

F1 was the only function where no queried point significantly surpassed the initial data best. The log transform was necessary for GP fitting but insufficient to guide search beyond the initial peak — the function appears to have an extremely sharp maximum that was well-sampled in the initial data, leaving little room for improvement within the available query budget.

The key modelling lesson is that data quality dominates data quantity at small sample sizes. Duplicate submissions for F4 and F5 (four and three wasted queries respectively) were more damaging than any strategic misjudgement, both wasting query budget and corrupting the GP's surface estimate. A minimum-distance duplicate detection safeguard — added in week 6 — should be treated as a mandatory first-line component in any sequential optimisation pipeline.
