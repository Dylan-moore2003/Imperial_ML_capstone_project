# Datasheet: BBO Capstone Project Dataset

---

## Motivation

**Why was this dataset created?**
This dataset was created as part of the Imperial College London Machine Learning programme Stage 2 capstone project. It supports the task of black-box optimisation (BBO) — finding the maximum of eight unknown synthetic functions through sequential, limited querying. Each function simulates a real-world task such as drug discovery, radiation detection, or robot control, where function evaluations are expensive or restricted.

**Who created it and for what purpose?**
The dataset was created by Dylan Moore (student, Imperial College London) as a record of all query decisions, submitted inputs, and received outputs across ten weeks of iterative optimisation. It serves both as the training data for a Gaussian Process surrogate model and as a reproducible log of the optimisation process.

**Was there any funding or external support?**
This dataset was produced as part of a taught academic programme. No external funding was involved.

---

## Composition

**What does the dataset contain?**
The dataset consists of two components per function:

1. **Initial data** (provided by the programme):
   - 8 files of initial inputs: `initial_inputs_f1.npy` through `initial_inputs_f8.npy`
   - 8 files of initial outputs: `initial_outputs_f1.npy` through `initial_outputs_f8.npy`
   - Shapes range from `(10,2)` to `(40,8)` for inputs, and `(N,1)` for outputs

2. **Weekly query data** (collected by the student):
   - One new input-output pair per function per week across 10 weeks
   - Stored in Python dictionaries within each weekly script (`NEW_DATA`)

**What is the size and format?**

| Function | Dimension | Initial Points | Weekly Queries | Total Points |
|---|---|---|---|---|
| F1 | 2D | 10 | 9 | 19 |
| F2 | 2D | 10 | 9 | 19 |
| F3 | 3D | 15 | 9 | 24 |
| F4 | 4D | 30 | 9 | 39 |
| F5 | 4D | 20 | 9 | 29 |
| F6 | 5D | 20 | 9 | 29 |
| F7 | 6D | 30 | 9 | 39 |
| F8 | 8D | 40 | 9 | 49 |

All inputs are continuous floats in `[0, 1]^d`. All outputs are single scalar floats.

**Are there any gaps or quality issues?**
Yes — several data quality issues are documented:

- **F4 duplicates:** Weeks 4, 5, and 7 submitted the same point `[0.384555, 0.428957, 0.409752, 0.392875]`, producing identical outputs. These entries are retained in the dataset for record accuracy but contribute no new information.
- **F5 duplicates:** Weeks 4 and 5 repeated the week 3 point `[0.860077, 0.983344, 0.984180, 0.991847]`. Week 9 returned the same maximum value again via a different mechanism.
- **F6 duplicate:** Week 6 repeated the week 5 point.
- **F1 output scale:** Outputs span approximately 120 orders of magnitude (`1e-124` to `1e-3`), rendering standard GP fitting unreliable on raw values. A log transform was applied from week 2 onward.
- **Spatial clustering:** F1 weekly queries are heavily clustered around `[0.73–0.78, 0.73–0.76]`, leaving most of the 2D space unexplored.

---

## Collection Process

**How were queries generated?**
Queries were generated using a Gaussian Process (GP) surrogate model with Matérn-2.5 kernel, fitted to all available data at each round. Three acquisition functions were computed for each function from week 3 onward:
- **Upper Confidence Bound (UCB):** `μ + κσ`
- **Expected Improvement (EI):** `(μ - f* - ξ)·Φ(Z) + σ·φ(Z)`
- **Probability of Improvement (PI):** `Φ((μ - f* - ξ)/σ)`

The user reviewed all three suggestions and selected one point to submit per function per week. Some queries were submitted manually (particularly for F1, F3, F5, F6, and F7 in later weeks) based on domain reasoning rather than GP output.

**Over what time frame?**
Data was collected over 10 consecutive weeks (approximately 10 weeks of the academic programme, one round per week).

**Were there any sampling biases?**
Yes. The explore/exploit trade-off — controlled by κ and ξ — introduced systematic biases:
- High κ periods (F4/F5 escape weeks) sampled widely but often landed in poor regions.
- Low κ periods (F7 late weeks, F3 late weeks) sampled tightly, leaving most of the input space unvisited.
- Manual queries introduced human judgement bias, particularly around visually prominent high-output regions.

---

## Preprocessing and Uses

**Have any transformations been applied?**

- **Log transform (F1 only):** `y_log = log(y)` for positive outputs; negative outputs assigned `min(y_log) - 50` as a penalty. This transformation was applied to F1 outputs before GP fitting from week 2 onward. The transform is not applied to stored output values — raw values are preserved in `NEW_DATA`.
- **Input standardisation:** All inputs were standardised using `sklearn.preprocessing.StandardScaler` before GP fitting in every week. This is an internal preprocessing step applied within the model, not to the stored data.
- **No imputation:** Missing or duplicate values were not removed or replaced. All submitted queries, including duplicates, are retained.

**What are the intended uses?**
- Training and evaluating GP surrogate models for sequential black-box optimisation
- Benchmarking acquisition functions (UCB, EI, PI) under limited query budgets
- Academic study of explore/exploit trade-offs in Bayesian optimisation
- Reproducibility and audit of the weekly optimisation strategy

**What are inappropriate uses?**
- Drawing conclusions about the true function form or global optima — the functions are unknown synthetic black boxes; the dataset only captures sampled regions
- Using duplicate entries (F4 weeks 4/5/7, F5 weeks 4/5, F6 week 6) as independent observations in statistical analyses
- Applying F1's raw outputs directly to a GP without the log transform
- Generalising findings to real-world physical or chemical systems without independent validation

---

## Distribution and Maintenance

**Where is the dataset available?**
The dataset (initial `.npy` files and weekly query logs embedded in Python scripts) is available in the project GitHub repository:
`https://github.com/[dylanmoore]/bbo-capstone` *(update with actual URL)*

**Terms of use:**
This dataset was produced for an academic capstone project under Imperial College London programme terms. It is shared publicly for peer review and reproducibility. The synthetic black-box functions are the intellectual property of the programme providers.

**Who maintains it?**
Dylan Moore (student author). The dataset is static upon project completion — no further updates are planned after the final submission.

**Are there any known issues that should be communicated to future users?**
- F4 and F5 contain duplicate entries that must be deduplicated before any statistical analysis
- F1 raw outputs require log transformation before GP fitting
- The dataset reflects a single student's query strategy and is not a representative sample of the full input space for any function

---

*Datasheet version: 1.0 — compiled at project completion (Week 10)*
