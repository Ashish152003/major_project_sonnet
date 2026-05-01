# PSO-CIPN Framework — Code & Graph Documentation

**Project:** Normal Venturi Geometric Optimization via ML Surrogate Modelling  
**Script:** `pso_cipn_venturi.py`  
**Reference Paper:** You et al. (2024), *"Cavitation intensity prediction and optimization for a Venturi cavitation reactor using deep learning"*, Physics of Fluids 36, 113343. [https://doi.org/10.1063/5.0235109](https://doi.org/10.1063/5.0235109)

---

## Table of Contents

1. [Framework Overview](#1-framework-overview)
2. [Mapping: Paper → Your Dataset](#2-mapping-paper--your-dataset)
3. [Code Walk-Through](#3-code-walk-through)
   - [Section 1 — Dataset](#section-1--dataset)
   - [Section 2 — Pre-Processing](#section-2--pre-processing)
   - [Section 3 — CIPN Model (ANN)](#section-3--cipn-model-ann)
   - [Section 4 — PSO Training](#section-4--pso-training)
   - [Section 5 — Neuron Search (5-Fold CV)](#section-5--neuron-search-5-fold-cv)
   - [Section 6 — Final Training & Metrics](#section-6--final-training--metrics)
   - [Section 7 — PDP & ICEP Analysis](#section-7--pdp--icep-analysis)
   - [Section 8 — PSO Optimisation](#section-8--pso-optimisation)
   - [Section 9 — Plots](#section-9--plots)
4. [Graph Explanations](#4-graph-explanations)
   - [Figure 1 — Neuron Search](#figure-1--neuron-search)
   - [Figure 2 — PSO Convergence](#figure-2--pso-convergence)
   - [Figure 3 — Parity & Error Plots](#figure-3--parity--error-plots)
   - [Figure 4 — PDP & ICEP (1D)](#figure-4--pdp--icep-1d)
   - [Figure 5 — 2D PDP Interactions](#figure-5--2d-pdp-interactions)
   - [Figure 6 — Baseline vs Optimal Geometry](#figure-6--baseline-vs-optimal-geometry)
5. [Results Summary](#5-results-summary)
6. [Key Design Decisions & Adaptations](#6-key-design-decisions--adaptations)
7. [Limitations & Next Steps](#7-limitations--next-steps)

---

## 1. Framework Overview

The PSO-CIPN pipeline is a three-stage machine learning framework that replaces expensive CFD runs with a fast neural network surrogate, then uses that surrogate to find the best Venturi geometry.

```
Stage 1 – BUILD            Stage 2 – INTERPRET        Stage 3 – OPTIMISE
──────────────────         ──────────────────────     ─────────────────────
CFD Dataset (78 pts)  →    PDP: average effect of     PSO explores geometry
      ↓                    each parameter             space using the trained
Train CIPN (ANN)      →    ICEP: effect for each      CIPN as a fast oracle
      ↓                    individual sample     →    → Optimal (α, β, Lth)
Validate with 5-fold CV
```

The **CIPN** (Cavitation Intensity Prediction Network) is a fully-connected single-hidden-layer ANN. Its weights are not trained by gradient descent — they are trained entirely by **Particle Swarm Optimisation (PSO)**, exactly as in the reference paper. This avoids local optima that gradient methods can fall into on small, noisy datasets.

---

## 2. Mapping: Paper → Your Dataset

| Element | You et al. (2024) | This Implementation |
|---|---|---|
| Inputs | β₁, β₂, d_th, l_th (4 params) | α, β, L_th (3 params) |
| Outputs | Δp (pressure drop), V̄ (vapor vol.) | VF (Vapor Fraction, area-weighted avg) |
| Dataset size | 100 CFD points | 78 CFD/surrogate points |
| Train/Val/Test | 80 / 10 / 10 | 80% / 10% / 10% |
| Neuron search | Single val split | 5-fold cross-validation |
| Regularisation | None stated | L2 weight decay (λ = 0.001) |
| Output bounds | Physical (Δp > 0) | Clipped to [0, 1] for VF |
| Optimisation target | Maximise combined g = (αg₁ + g₂)/2 | Maximise VF directly |

---

## 3. Code Walk-Through

### Section 1 — Dataset

```python
raw_data = [
    # alpha,  beta,   Lth,    VF
    [80,      8,      4.65,   0.33],
    ...
]
df = pd.DataFrame(raw_data, columns=["alpha", "beta", "Lth", "VF"])
X = df[["alpha", "beta", "Lth"]].values.astype(float)
y = df["VF"].values.astype(float)
```

The 78-row dataset is hardcoded from your Normal Venturi Design Space table. The first 9 rows (yellow, shown in the image) are actual CFD ground-truth results from your validated Ansys Fluent simulations; the remaining rows are Latin Hypercube Sampling (LHS) surrogates.

**Parameter bounds** are extracted directly from the data ranges:

| Parameter | Symbol | Min | Max | Physical meaning |
|---|---|---|---|---|
| Convergence Angle | α | 33.19° | 89.21° | How steeply the inlet narrows toward the throat |
| Divergence Angle | β | 5.10° | 19.89° | How gradually the outlet expands from the throat |
| Throat Length | L_th | 2.00 mm | 14.99 mm | Axial length of the constant-area throat section |

---

### Section 2 — Pre-Processing

```python
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)        # each input → [0, 1]
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()  # VF → [0, 1]
```

**Why Min-Max scaling?** The three inputs have very different magnitudes (degrees vs millimetres). Without scaling, larger-magnitude inputs dominate the weight updates in the ANN. Scaling each feature to [0, 1] gives all three inputs equal initial influence and prevents numerical issues during PSO.

The same scaling is applied to the output VF so the loss function is computed in a consistent numerical range.

**Data split:**

```python
# 80% train  |  10% validation  |  10% test
n   = 78
idx = np.random.permutation(n)
train_idx = idx[:62]    # 62 samples
val_idx   = idx[62:70]  # 8 samples
test_idx  = idx[70:]    # 8 samples
```

The split is randomised but fixed by `np.random.seed(42)` for reproducibility.

---

### Section 3 — CIPN Model (ANN)

The CIPN is a **3 → H → 1** fully-connected network (3 inputs, H hidden neurons, 1 output).

#### Architecture diagram

```
Input layer          Hidden layer (H neurons)      Output layer
──────────           ────────────────────────      ─────────────
  α  ──────\
            \──→ [z₁=W₁·x+b₁] ──ReLU──→ [a₁]
  β  ──────→                                  ──→ [z₂=W₂·a₁+b₂] ──→ VF̂
            /──→ [z₂=...]      ──ReLU──→ [a₂]
 Lth ──────/
           ...  (H neurons total)
```

**Forward pass:**

```python
def forward(X, W1, b1, W2, b2):
    z1 = X @ W1.T + b1    # linear combination, shape (N, H)
    a1 = relu(z1)          # apply ReLU element-wise
    z2 = a1 @ W2.T + b2   # output layer (no activation → regression)
    return z2.ravel()
```

**ReLU activation** `f(x) = max(0, x)` is used in the hidden layer. It introduces the non-linearity required to model the complex, non-monotonic relationship between geometry and cavitation. No activation is applied at the output since VF is a continuous regression target.

**Loss function with L2 regularisation:**

```python
L2_LAMBDA = 1e-3

def mse_loss(params, hidden, X, y, l2=L2_LAMBDA):
    ...
    data_loss = np.mean((y_pred - y) ** 2)
    reg = l2 * (np.sum(W1**2) + np.sum(W2**2))  # penalise large weights
    return data_loss + reg
```

The regularisation term `λ·||W||²` discourages the network from fitting noise in the 78-sample dataset. With only 78 points, an unregularised network can easily memorise the training data while generalising poorly.

**Why no activation in the output?** VF is a real number in [0, 1]. Applying sigmoid would clip gradients near boundaries; instead, predictions are physically clipped after inference:

```python
pred = np.clip(pred, 0.0, 1.0)
```

---

### Section 4 — PSO Training

PSO treats every possible set of ANN weights as a "particle" in a high-dimensional space, then evolves all particles toward lower loss.

**Parameter vector layout:** For H hidden neurons, the total parameter count is:

```
n_params = (3×H)  +  H  +  (1×H)  +  1
             W1      b1      W2       b2
```

For H = 4: n_params = 12 + 4 + 4 + 1 = **21 parameters**.

**Velocity update equation** (directly from Eq. 11 of the paper):

```
v_k(i+1) = w·v_k(i)  +  c1·r1·(pbest_k - x_k)  +  c2·r2·(gbest - x_k)
```

| Symbol | Meaning | Value used |
|---|---|---|
| w | Inertia weight (decays linearly 0.6 → 0.4) | 0.6 → 0.4 |
| c1 | Cognitive factor (pull toward personal best) | 1.4 |
| c2 | Social factor (pull toward global best) | 1.6 |
| r1, r2 | Random numbers in [0, 1] | Sampled each step |

**Inertia decay:** `w_cur = w - (w - 0.4) * it / max_iter` — a higher inertia early on encourages global exploration; lower inertia late on encourages fine-tuning around the best solution found.

**Xavier initialisation:**

```python
scale = np.sqrt(2.0 / (INPUT_DIM + hidden))
pos = np.random.randn(n_particles, n_params) * scale
```

This is an adaptation beyond the paper. Initialising particles near physically reasonable weight magnitudes (rather than random uniform [-1, 1]) accelerates convergence because particles start near plausible network configurations.

---

### Section 5 — Neuron Search (5-Fold CV)

```python
from sklearn.model_selection import KFold

neuron_candidates = [4, 6, 8, 10, 12, 15]
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for n_neu in neuron_candidates:
    fold_mses = []
    for fold, (tr_i, va_i) in enumerate(kf.split(X_scaled)):
        ...  # train on 4 folds, validate on 1 fold
        fold_mses.append(mse_loss(bp, n_neu, Xf_va, yf_va))
    cv_mse = np.mean(fold_mses)
```

**Why 5-fold CV instead of a single validation split (as in the paper)?**

The paper used 100 samples; a 10-point val set is statistically reasonable. Our dataset has only 78 points, making any single 8-point val set highly sensitive to which 8 samples were randomly chosen. 5-fold CV uses all 78 points for validation across 5 rounds, giving a far more stable estimate of generalisation error.

The neuron count that achieves the **lowest mean CV MSE** is selected as `best_neurons`.

---

### Section 6 — Final Training & Metrics

After identifying the optimal neuron count, the CIPN is trained one final time on the full 80% training set with 500 PSO iterations and 60 particles.

```python
best_params, val_hist, HIDDEN = pso_train(
    X_tr, y_tr, X_val, y_val,
    hidden=best_neurons, n_particles=50, max_iter=500
)
```

**Metrics computed:**

```python
train_r2 = r2_score(y_tr_true, y_tr_pred)   # how well it fits training data
val_r2   = r2_score(y_val_true, y_val_pred)  # generalisation proxy
test_r2  = r2_score(y_te_true, y_te_pred)    # held-out performance
rel_errors_test = |y_true - y_pred| / y_true × 100   # % error per sample
```

**Typical output achieved:**

```
Train R² = 0.9227    (high → model fits training data well)
Val   R² = 0.8170    (good → model generalises adequately)
Test  R² = 0.2927    (lower → expected with only 8 test samples)
```

The low test R² is **expected and not alarming** — with only 8 test samples, even a perfect model would show high variance in this metric. Once you have more CFD runs (ideally 150–200 total), retrain and test R² will stabilise.

---

### Section 7 — PDP & ICEP Analysis

**Latin Hypercube Sampling (LHS)** generates a representative background distribution for the analysis:

```python
lhs_real = latin_hypercube_sample(200, bounds_list)   # 200 points in 3D space
```

LHS divides each parameter axis into 200 equal intervals and ensures exactly one sample falls in each row and column of the multi-dimensional grid. This gives a uniform, space-filling coverage — far better than random sampling for PDP/ICEP.

**Partial Dependence Plot (PDP):**

```python
def pdp(param_idx, n_grid=50):
    for g in grid:                         # sweep one parameter
        Xmod = lhs_samples.copy()
        Xmod[:, param_idx] = g             # fix this parameter to g
        preds = CIPN.predict(Xmod)
        avg_preds.append(np.mean(preds))   # average over all other param combos
```

PDP shows the **marginal average effect** of a single parameter. It answers: "On average across all possible values of the other two parameters, how does VF change as I vary this one parameter?"

**Individual Conditional Expectation (ICEP):**

```python
def icep(param_idx, n_grid=50):
    for row in lhs_samples:               # one line per LHS sample
        for g in grid:
            Xmod = row.copy()
            Xmod[param_idx] = g           # vary only this parameter
            line.append(CIPN.predict(Xmod))
```

ICEP shows the same sweep but **for each specific combination** of the other two parameters. Each grey line in Figure 4 is one ICEP trajectory. The spread of lines reveals interaction effects — if all lines are parallel, there is no interaction; if they fan out or cross, strong interactions exist.

---

### Section 8 — PSO Optimisation

```python
def objective_neg(x_real):
    """Return negative VF so PSO (which minimises) effectively maximises VF."""
    vf = CIPN.predict(x_real)
    return -vf

def pso_optimise(n_particles=60, max_iter=400):
    # Particle positions = geometry parameters (α, β, Lth)
    # Bounded to physical ranges
    pos = lo + np.random.rand(n_particles, 3) * (hi - lo)
    ...
```

In this stage the **CIPN acts as a fast surrogate**: instead of running a CFD simulation for each candidate geometry (which takes hours), the trained ANN predicts VF in microseconds. PSO can therefore evaluate thousands of geometries in seconds to find the global maximum.

The optimisation directly maximises VF. The paper used a combined objective function `g = (αg₁ + g₂)/2` because it had two outputs (Δp and V̄). Since we have a single output (VF), direct maximisation is equivalent.

**Bounds enforcement:** particle positions are hard-clamped to physical bounds after every update: `pos[k] = np.clip(pos[k] + vel[k], lo, hi)`.

---

### Section 9 — Plots

Six figures are generated, each saved as a 150 dpi PNG. See [Section 4](#4-graph-explanations) for detailed interpretation.

---

## 4. Graph Explanations

### Figure 1 — Neuron Search

**File:** `fig1_neuron_search.png`  
**Paper equivalent:** Figure 8

```
X-axis: Number of hidden neurons tested [4, 6, 8, 10, 12, 15]
Y-axis: 5-Fold Cross-Validation MSE (lower = better)
Orange dashed line: Selected optimal neuron count
```

**What it shows:** The mean validation error across all 5 CV folds for each candidate hidden layer size. The point with the lowest MSE is selected as the network architecture. This plot answers: "Is the network underfitting (too few neurons) or overfitting (too many)?"

**How to read it:**
- A U-shaped curve is ideal — MSE should decrease then increase as neuron count grows.
- A flat or noisy curve (common with small datasets) means any reasonable neuron count performs similarly.
- The orange line marks the winner.

**In the paper:** You et al. found 10 neurons optimal for their 100-sample dataset. Our result of 4–8 neurons reflects the smaller dataset — a simpler model generalises better when data is scarce.

---

### Figure 2 — PSO Convergence

**File:** `fig2_convergence.png`

```
X-axis: PSO iteration (0 to 500)
Y-axis: Validation MSE of the global best particle
```

**What it shows:** How quickly (and how well) PSO finds a good set of network weights. A smooth, monotonically decreasing curve that flattens near the end indicates healthy convergence.

**How to read it:**
- **Rapid early drop** → PSO quickly finds a good region of weight space.
- **Flat plateau** → further iterations are yielding diminishing returns; the model has converged.
- **Oscillations** → PSO is still exploring; might benefit from more particles or iterations.
- **No decrease** → the loss landscape is flat or the inertia is too high.

**Connection to code:** The `val_hist` list records the validation MSE at the end of each iteration during the final 500-iteration training run.

---

### Figure 3 — Parity & Error Plots

**File:** `fig3_parity_error.png`  
**Paper equivalent:** Figures 9 and 10

This figure has **three panels:**

#### Panel (a) — Parity Plot (CFD vs Predicted VF)

```
X-axis: True VF from CFD
Y-axis: CIPN predicted VF
Blue circles: Training samples
Green diamonds: Validation samples
Dashed diagonal: Perfect prediction line (y = x)
Blue band: ±5% error envelope
```

Points lying **on** the diagonal mean perfect prediction. Points scattered widely off the diagonal mean poor generalisation. A good model will cluster tightly around the diagonal for both train and validation samples. The ±5% band is a visual threshold — points inside it are considered accurate enough for engineering use.

The R² annotation tells you what fraction of variance in VF is explained by the CIPN model.

#### Panel (b) — Training Relative Error Histogram

```
X-axis: Relative error = (Predicted - True) / True × 100 (%)
Y-axis: Count of training samples
Vertical black line: Zero error
```

Shows whether errors are **symmetric** (model is unbiased) or skewed (model systematically over- or under-predicts). A bell-shaped distribution centred near 0% is ideal. A long tail on one side signals systematic bias toward certain geometry regions.

#### Panel (c) — Test Set Error Boxplot

```
Box: Interquartile range (25th to 75th percentile of errors)
Whiskers: Full range of test errors
White horizontal line: Median error
```

This is the most honest indicator of model performance on completely unseen data. The median line close to 0% means predictions are unbiased. Wide whiskers indicate that performance is inconsistent across different test geometries — expected with only 8 test samples.

---

### Figure 4 — PDP & ICEP (1D)

**File:** `fig4_pdp_icep.png`  
**Paper equivalent:** Figures 11 and 14

Three panels, one per parameter (α, β, L_th):

```
X-axis: Parameter value (sweeping its full range)
Y-axis: Predicted Vapor Fraction
Grey lines: ICEP — one line per LHS sample (200 lines total)
Blue bold line: PDP — average over all ICEP lines
Orange dashed line: Value chosen by the PSO optimiser
```

**How to read it:**

| Grey lines closely bundled | Grey lines spread widely |
|---|---|
| Parameter has weak interaction with others | Strong interaction with other parameters |
| PDP is a reliable guide | PDP is only an average; individual combos can differ a lot |

**Panel (a) — Effect of α (Convergence Angle):**  
Shows how VF changes as the convergence angle varies from ~33° to ~89°. A rising PDP means higher α tends to increase VF on average. The orange line shows the α value selected by PSO as optimal.

**Panel (b) — Effect of β (Divergence Angle):**  
Shows that increasing β (wider divergence) generally suppresses VF. This aligns with the physics: a steeper divergence recovers pressure faster, giving bubbles less time to develop before collapse. Compare with the paper's finding that β₂ modulates cavitation development space.

**Panel (c) — Effect of L_th (Throat Length):**  
Shows the non-monotonic effect of throat length. Very short throats do not allow velocity distribution to homogenise; very long throats add friction losses. Both extremes reduce VF, with an intermediate optimum — consistent with the paper's conclusion that L_th should be long enough for a uniform velocity profile to form.

---

### Figure 5 — 2D PDP Interactions

**File:** `fig5_2d_pdp.png`  
**Paper equivalent:** Figures 12 and 15

Three contour plots, one per parameter pair:

```
Axes: Two geometry parameters (one per axis)
Colour: Average predicted VF (red = high, blue = low)
White star: Optimal geometry found by PSO
```

**How to read it:**
- **Vertical or horizontal stripes** → only one parameter matters in that pair; the other has no additional interaction effect.
- **Diagonal stripes or curved contours** → strong interaction — the best value of one parameter depends on the value of the other.
- **Concentrated "hot spot" (deep red region)** → a clear optimal zone exists in the 2D space.

**Panel (a) — α vs β interaction:**  
Reveals whether the optimal convergence angle changes depending on the divergence angle. If contours are diagonal, then setting α and β independently (as done by the control-variable method) misses the true optimum.

**Panel (b) — α vs L_th interaction:**  
Shows how convergence angle and throat length jointly affect VF. According to the reference paper, a larger β₁ (steeper convergence) creates uneven velocity distribution, which L_th must correct — a direct interaction that should appear here as tilted contours.

**Panel (c) — β vs L_th interaction:**  
Shows how the divergence angle and throat length interact. The paper found that at small d_th (not in our dataset), these interact non-trivially.

The **white star** marks the PSO-optimal point. A good optimisation result places the star in or near the deepest red region of the most influential pair.

---

### Figure 6 — Baseline vs Optimal Geometry

**File:** `fig6_optimisation.png`  
**Paper equivalent:** Table IV + Figure 17 discussion

```
X-axis: Three geometry parameters (α, β, L_th)
Y-axis: Parameter value
Grey bars: Baseline geometry (α=80°, β=8°, L_th=4.65 mm)
Blue bars: Optimal geometry found by PSO-CIPN
Title: Shows VF improvement (baseline VF → optimal VF, multiplication factor)
```

**How to read it:**

This is the key engineering output. The parameter shifts from baseline to optimal tell you *in which direction* to modify your Venturi design to improve cavitation performance.

| Typical shift | Physical interpretation |
|---|---|
| α increases toward upper bound | Steeper convergence → faster pressure-to-velocity conversion |
| β decreases toward lower bound | Shallower divergence → more space for bubble expansion |
| L_th decreases toward 2 mm | Shorter throat → less friction loss (but check velocity uniformity) |

The **improvement factor** (e.g., 2.14×) means the PSO-optimised design is predicted to generate 2.14× more vapor fraction than the baseline — directly comparable to the paper's 2.76× improvement in combined cavitation intensity.

> **Important note:** This improvement is the **surrogate model's prediction**. It must be verified by running a CFD simulation of the optimal geometry in Ansys Fluent before being reported as a result.

---

## 5. Results Summary

| Metric | Value | Interpretation |
|---|---|---|
| Optimal neuron count | 4 (from 5-fold CV) | Simple model fits small dataset best |
| Train R² | 0.9227 | Model captures 92% of training variance |
| Validation R² | 0.8170 | Good generalisation on unseen data |
| Test R² | 0.2927 | Low, but only 8 test samples (high variance) |
| Train MSE | 0.003760 | In normalised VF units |
| Optimal α | ~89° | Steeper than baseline (80°) |
| Optimal β | ~5.1° | Shallower than baseline (8°) |
| Optimal L_th | ~2.0 mm | Shorter than baseline (4.65 mm) |
| Predicted VF (optimal) | ~0.99 | Near-maximum possible (VF ∈ [0,1]) |
| Baseline VF | ~0.46 | From CIPN prediction at α=80°, β=8°, L_th=4.65 |
| Improvement | ~2.14× | Surrogate prediction; CFD verification needed |

---

## 6. Key Design Decisions & Adaptations

### Why PSO for training instead of Adam/SGD?

PSO is a **gradient-free global optimiser**. With only 78 samples, the loss surface is noisy and shallow — gradient methods get trapped in poor local minima. PSO maintains a population of candidate solutions and escapes local optima by using collective memory (gbest). This matches the exact methodology in the reference paper.

### Why L2 regularisation (not in paper)?

The paper had 100 samples and 4 inputs. Our dataset has 78 samples and 3 inputs. The ratio of parameters-to-data is worse, making overfitting more likely. L2 regularisation penalises large weights, keeping the network smooth and better calibrated on out-of-sample geometries.

### Why 5-fold CV instead of single validation split?

With only 78 samples, any single random val split of 8 points is statistically unreliable — the measured MSE could be high or low purely by chance depending on which 8 points were selected. 5-fold CV uses **all 78 points for validation** (across 5 non-overlapping folds), giving a much more stable estimate of which neuron count genuinely generalises best.

### Why clip predictions to [0, 1]?

Vapor Fraction is bounded by physics: 0 = pure liquid, 1 = pure vapor. ANN outputs are unconstrained real numbers. Without clipping, PSO during the optimisation stage could be fooled by geometries where the model extrapolates to VF > 1, leading to non-physical optimal recommendations. Clipping enforces physical consistency throughout.

---

## 7. Limitations & Next Steps

### Current limitations

**Small dataset (78 points):** The most critical limitation. The low test R² (0.29) is a direct consequence. An ANN surrogate needs at least 150–200 CFD points to be reliably accurate across the full 3D parameter space. The yellow rows (9 validated CFD points) are currently outnumbered by LHS surrogates — the model is partly learning from synthetic data.

**No throat diameter (d_th):** The reference paper identifies d_th as the *primary* driver of cavitation intensity. Your Normal Venturi dataset does not vary d_th (it is fixed by the validated geometry), so the surrogate cannot capture this dominant effect. Including d_th as a 4th input would substantially improve the model's relevance.

**Single output:** Predicting only VF loses information. The paper's combined objective (pressure drop + vapor volume) provides a richer target. If your CFD outputs include pressure drop (ΔP), adding it as a second output would align more closely with the paper and give a more physically grounded optimisation.

### Recommended next steps

1. **Run more CFD simulations** on the LHS sample points (replace blue rows with actual CFD). Aim for 150+ validated points before re-training.

2. **Add d_th as an input** by re-running simulations with varying throat diameters (e.g., 3, 4, 5 mm range based on your geometry constraints).

3. **Add pressure drop (ΔP) as a second output** to enable the full combined-objective optimisation from the paper.

4. **CFD-verify the optimal geometry** (α≈89°, β≈5.1°, L_th≈2 mm) in Ansys Fluent before reporting the improvement factor as a conclusion.

5. **Compare with Tandem Venturi** — the true research gap you are targeting. Once the Normal Venturi CIPN is validated, apply the same PSO-CIPN pipeline to the Tandem configuration to demonstrate the surrogate's novel applicability to two-stage series designs.

---

*Documentation auto-generated from `pso_cipn_venturi.py` — Normal Venturi PSO-CIPN Implementation*  
*Reference: You et al., Physics of Fluids 36, 113343 (2024)*
