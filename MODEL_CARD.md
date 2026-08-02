# Model Card: Bayesian Optimisation Strategy for BBO Capstone

---

## Overview

| Field | Detail |
|---|---|
| **Name** | GP-UCB/EI/PI Bayesian Optimisation Strategy |
| **Type** | Sequential black-box optimisation via Gaussian Process surrogate |
| **Version** | 1.0 (final, Week 10) |
| **Author** | Dylan Moore, Imperial College London |
| **Framework** | scikit-learn (GP), scipy (acquisition functions), numpy, matplotlib |
| **Kernel** | Matérn-2.5 with automatic length scale optimisation |

---

## Intended Use

**Suitable for:**
- Sequential optimisation of expensive black-box functions with limited query budgets (fewer than ~50 total evaluations)
- Functions defined on continuous bounded input spaces (assumed `[0,1]^d`)
- Maximisation tasks where no gradient information is available
- Low-to-moderate dimensional problems (2D–8D tested)

**Not suitable for:**
- Discrete or combinatorial optimisation problems
- Functions with known analytical form (gradient-based methods are preferable)
- High-dimensional spaces (>10D) with very few data points — GP covariance estimation becomes unreliable
- Real-time or latency-constrained settings — GP fitting with 5 restarts is not fast
- Functions with discontinuities or non-stationary behaviour that violates the Matérn smoothness assumption

---

## Strategy Details

### Core Architecture
A single **Gaussian Process** with Matérn-2.5 kernel is fitted to all available data at each round. The Matérn-2.5 kernel assumes the function is twice differentiable — smooth but not infinitely so — which is the standard assumption for real-world black-box functions. Inputs are standardised via `StandardScaler` before fitting. Kernel hyperparameters (length scale and amplitude) are optimised by maximising the marginal likelihood with 5 random restarts.

Three **acquisition functions** are computed for each function at every round:

| Acquisition | Formula | Role |
|---|---|---|
| UCB | `μ + κσ` | Tunable explore/exploit via κ |
| EI | `(μ-f*-ξ)·Φ(Z) + σ·φ(Z)` | Rewards large improvements |
| PI | `Φ((μ-f*-ξ)/σ)` | Probability of any improvement |

All three are scored over 10,000 random candidates drawn uniformly from `[0,1]^d`. The user reviews all three suggestions and selects one to submit.

### Evolution Across Ten Rounds

**Weeks 1–2:** GP + UCB only. Per-function κ values assigned based on data density relative to dimensionality. F1 log transform introduced after week 1 revealed outputs spanning 120 orders of magnitude.

**Week 3:** EI and PI added alongside UCB. Per-function ξ values introduced. Manual query used for F1 to directly target the known best region.

**Weeks 4–5:** Accidental duplicate submissions for F4 and F5 (same point submitted multiple times due to pipeline issues). Recognised and flagged.

**Week 6:** F4 and F5 κ spiked to 4.0 (escape mode) after three consecutive identical outputs confirmed local maximum entrapment. Duplicate detection added to the codebase.

**Week 7:** F7 switched from manual perturbation strategy to GP exploitation — GP discovered a dramatically better region (`2.084` vs manual best `1.365`), validating the switch.

**Weeks 8–10:** Increasingly exploitative across most functions as data accumulated. Local search radius introduced for F4 in week 9 (candidates sampled within radius 0.15 of known best). Final week used manual queries for F1, F5, and F6 to extract maximum value from known good regions.

### Per-Function Parameter Summary (Final Week)

| F | Dim | Mode | κ | ξ | Best Output | Notes |
|---|---|---|---|---|---|---|
| F1 | 2D | Manual | — | — | `7.71e-16` | Log transform; best in initial data |
| F2 | 2D | Slight exploit | 0.8 | 0.02 | `0.699` | Steady improvement weeks 1–7 |
| F3 | 3D | Exploit hard | 0.3 | 0.005 | `-0.019` | New queried best week 9 |
| F4 | 4D | Exploit | 1.0 | 0.03 | `0.368` | Duplicate issue; may be near maximum |
| F5 | 4D | Manual | — | — | `5946.89` | Explosive early growth; plateau reached |
| F6 | 5D | Manual | — | — | `-0.259` | Steady improvement weeks 4–5 |
| F7 | 6D | Exploit hard | 0.3 | 0.005 | `2.334` | GP dramatically outperformed manual |
| F8 | 8D | Exploit | 1.0 | 0.02 | `9.945` | Consistent strong results throughout |

---

## Performance

**Metrics used:**
- **Best output found** (primary): maximum observed output value across all queries for each function
- **Week-on-week improvement**: directional trend of outputs across rounds
- **Local maximum detection**: identified when GP σ was low but outputs stagnated (triggered κ increase)

**Summary of improvements over initial data:**

| F | Initial Best | Final Best | Improved? |
|---|---|---|---|
| F1 | `7.71e-16` | `7.71e-16` | No new best found |
| F2 | `0.611` | `0.699` | ✓ +14% |
| F3 | `-0.035` | `-0.019` | ✓ +46% (less negative) |
| F4 | `-4.03` | `0.368` | ✓ Sign flip |
| F5 | `1089` | `5947` | ✓ +446% |
| F6 | `-0.714` | `-0.259` | ✓ +64% (less negative) |
| F7 | `1.365` | `2.334` | ✓ +71% |
| F8 | `9.60` | `9.945` | ✓ +3.6% |

**Notable findings:**
- F5 showed the most dramatic improvement — outputs rose from `1089` to `5947` over three consecutive weeks before plateauing
- F7's switch from manual to GP exploitation in week 7 produced the single largest week-on-week jump (`1.365` → `2.084`)
- F1 was the only function where the initial dataset's best point was never surpassed by a weekly query

---

## Assumptions and Limitations

**Key assumptions:**

1. **Smoothness:** The Matérn-2.5 kernel assumes the function is smooth (twice differentiable). Sharp peaks or discontinuities would violate this and cause the GP to systematically underestimate the true maximum.

2. **Stationarity:** The kernel assumes the function's correlation structure is the same across the entire input space. In practice, some functions may have heterogeneous landscapes.

3. **Bounded input space:** All functions are assumed to live in `[0,1]^d`. If the true optimum lies outside this range, it cannot be found.

4. **Noiseless observations:** The GP is fitted with `alpha=1e-6` (near-zero noise). If outputs contain measurement noise, the GP will overfit to noisy observations.

**Limitations:**

- **One query per week:** The hard budget constraint means no parallel exploration. A single poor query wastes a full week.
- **Duplicate submissions:** F4 and F5 each lost three effective queries to duplicate submissions, reducing their useful dataset by approximately 30%.
- **Local maximum risk:** UCB and EI with low κ/ξ are susceptible to exploitation of local maxima. The escape heuristic (spike κ when stagnating) is reactive rather than proactive.
- **Manual query bias:** Human intuition guided several query decisions, introducing non-systematic bias that a purely automated pipeline would avoid.
- **Generalisation:** This strategy was tested on eight specific synthetic functions. Performance on functions with very different characteristics (multimodal, discontinuous, highly anisotropic) may differ significantly.

---

## Ethical Considerations

**Transparency:**
All query decisions, parameter values, and strategic reasoning are documented in weekly Python scripts and accompanying reflections. The decision trail from week 1 to week 10 is fully reproducible given the initial data files.

**Reproducibility:**
The `NEW_DATA` dictionary embedded in each weekly script contains the complete history of submitted inputs and received outputs. Running any weekly script on the original initial data will reproduce exactly the GP surface, acquisition function scores, and suggested query points for that week.

**Limitations of transparency:**
Some parameter choices (particularly κ and ξ adjustments) involved subjective judgement that is documented in comments but not formally formalised as decision rules. A future version would encode these as explicit trigger conditions (e.g. "if output unchanged for 2 consecutive weeks and σ < threshold, multiply κ by 2").

**Appropriate use in real-world contexts:**
This approach is appropriate for research and industrial settings where function evaluations are genuinely expensive (hyperparameter tuning, physical experiments, clinical trials). It should not be applied to safety-critical decisions without human review of each query suggestion, and the duplicate-detection safeguard should be treated as a minimum requirement in any production deployment.

---

*Model Card version: 1.0 — compiled at project completion (Week 10)*
