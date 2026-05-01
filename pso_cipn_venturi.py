"""
PSO-CIPN Framework for Normal Venturi Geometric Optimization
============================================================
Adapted from: You et al. (2024), "Cavitation intensity prediction and
optimization for a Venturi cavitation reactor using deep learning",
Physics of Fluids 36, 113343. https://doi.org/10.1063/5.0235109

Dataset: Normal Venturi Design Space
Inputs : alpha (Convergence Angle, °), beta (Divergence Angle, °),
         Lth (Throat Length, mm)
Output : Vapor Fraction (Area-Wtd Avg)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATASET  (from Normal Venturi Design Space image)
# ─────────────────────────────────────────────────────────────────────────────
raw_data = [
    # alpha,  beta,   Lth,    VF
    [80,      8,      4.65,   0.33],
    [80,      12.5,   4.65,   0.11],
    [80,      16,     4.65,   0.03],
    [80,      8,      4.65,   0.33],
    [67.5,    8,      4.65,   0.27],
    [45,      8,      4.65,   0.15],
    [80,      8,      4.65,   0.33],
    [80,      8,      8.5,    0.14],
    [80,      8,      12.5,   0.03],
    [51.75,   12.27,  12.93,  0.0386],
    [33.19,   6.37,   2.79,   0.5584],
    [73.1,    11.11,  8.31,   0.1202],
    [36.41,   17.61,  13.41,  0.0012],
    [77.26,   7.93,   11.44,  0.1412],
    [48.06,   6.66,   14.66,  0.0691],
    [41.47,   9.33,   11.55,  0.0535],
    [60.61,   7.69,   9,      0.2056],
    [69.98,   7.08,   3.88,   0.6868],
    [43.1,    11.26,  5.74,   0.1347],
    [58.75,   14.89,  3.85,   0.105],
    [40.55,   9.71,   12.16,  0.0563],
    [88.21,   12.61,  12.41,  0.0455],
    [37.24,   15.56,  3,      0.0711],
    [84.3,    19.36,  7.47,   0.0274],
    [58.12,   13.56,  9.94,   0.0496],
    [80.41,   8.76,   10.22,  0.1573],
    [61.56,   8.4,    4.63,   0.4127],
    [80.1,    18.97,  5.36,   0.0317],
    [71.89,   10.2,   4.12,   0.3375],
    [46.71,   12.44,  11.04,  0.0505],
    [61.37,   9.25,   4.8,    0.3239],
    [67.31,   6.04,   4.58,   0.7333],
    [56.16,   19.44,  3.38,   0.0434],
    [38.9,    13.12,  2.04,   0.1645],
    [76.89,   14.61,  5.55,   0.1095],
    [66.13,   16.77,  9.46,   0.0181],
    [69.14,   7.31,   2.73,   0.8025],
    [70.55,   11.57,  8.62,   0.1072],
    [48.81,   5.77,   3.21,   0.7902],
    [78.89,   17.29,  8.81,   0.0332],
    [65.4,    6.27,   7.1,    0.417],
    [53.95,   18.49,  4.36,   0.0456],
    [64.72,   10.42,  12.59,  0.0651],
    [44.07,   14.07,  13.25,  0.011],
    [73.85,   8.96,   8.34,   0.2017],
    [36.14,   5.1,    10.01,  0.199],
    [47.55,   18.71,  7.26,   0.0205],
    [40.08,   16.82,  9.07,   0.0167],
    [78.44,   14.65,  3.5,    0.1498],
    [38.4,    9.82,   13.94,  0.0251],
    [62.8,    10.82,  12.4,   0.0442],
    [85.47,   17.94,  5,      0.0717],
    [89.21,   15.23,  6.65,   0.092],
    [88.46,   8.58,   10.87,  0.1572],
    [45.33,   18.78,  14.59,  0.0158],
    [55.58,   19.69,  6.89,   0.0244],
    [66.69,   5.32,   2.27,   0.9896],
    [54.66,   13.28,  6.21,   0.0925],
    [72.86,   7.41,   5.91,   0.4419],
    [52.82,   16.27,  10.72,  0.01],
    [81.4,    15.5,   14.24,  0.0197],
    [84.93,   16.03,  11.15,  0.0298],
    [42.24,   13.77,  6.27,   0.0603],
    [59.18,   17.74,  14.99,  0.0177],
    [86.99,   17.08,  9.34,   0.0395],
    [82.82,   11.78,  14.36,  0.0294],
    [63.94,   16.5,   11.97,  0.0277],
    [57.34,   8.19,   7.69,   0.2344],
    [68.58,   9.98,   9.79,   0.1287],
    [86.65,   14.32,  6.63,   0.0892],
    [34.59,   13.91,  5.32,   0.073],
    [75.53,   15.88,  2.49,   0.1396],
    [50.91,   11.87,  13.85,  0.0329],
    [35.18,   12.93,  8.07,   0.0614],
    [52.47,   19.89,  7.86,   0.0198],
    [50.1,    6.77,   13.54,  0.0979],
    [82.13,   10.76,  13.11,  0.0698],
    [44.59,   5.59,   11.81,  0.156],
    [74.75,   18.28,  10.47,  0.016],
]

df = pd.DataFrame(raw_data, columns=["alpha", "beta", "Lth", "VF"])
X = df[["alpha", "beta", "Lth"]].values.astype(float)
y = df["VF"].values.astype(float)

# Parameter bounds from dataset
BOUNDS = {
    "alpha": (33.19, 89.21),
    "beta":  (5.10,  19.89),
    "Lth":   (2.00,  14.99),
}
param_names  = ["α (Convergence Angle °)", "β (Divergence Angle °)", "Lth (Throat Length mm)"]
param_keys   = ["alpha", "beta", "Lth"]

# ─────────────────────────────────────────────────────────────────────────────
# 2. PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# Split: 80% train, 10% val, 10% test
n = len(X_scaled)
idx = np.random.permutation(n)
train_idx = idx[:int(0.8*n)]
val_idx   = idx[int(0.8*n):int(0.9*n)]
test_idx  = idx[int(0.9*n):]

X_tr, y_tr = X_scaled[train_idx], y_scaled[train_idx]
X_val, y_val = X_scaled[val_idx], y_scaled[val_idx]
X_te, y_te = X_scaled[test_idx], y_scaled[test_idx]

# ─────────────────────────────────────────────────────────────────────────────
# 3. CIPN MODEL  (ANN: 3 → hidden → 1, single hidden layer, ReLU)
# ─────────────────────────────────────────────────────────────────────────────
INPUT_DIM  = 3
OUTPUT_DIM = 1

def relu(x):
    return np.maximum(0, x)

def forward(X, W1, b1, W2, b2):
    """Single hidden-layer ANN with ReLU."""
    z1 = X @ W1.T + b1          # (N, H)
    a1 = relu(z1)               # (N, H)
    z2 = a1 @ W2.T + b2         # (N, 1)
    return z2.ravel()

L2_LAMBDA = 1e-3   # L2 regularisation weight

def mse_loss(params, hidden, X, y, l2=L2_LAMBDA):
    H = hidden
    w_split = INPUT_DIM * H
    b_split = w_split + H
    W1 = params[:w_split].reshape(H, INPUT_DIM)
    b1 = params[w_split:b_split]
    W2 = params[b_split:b_split + H].reshape(OUTPUT_DIM, H)
    b2 = params[b_split + H:]
    y_pred = forward(X, W1, b1, W2, b2)
    data_loss = np.mean((y_pred - y) ** 2)
    reg = l2 * (np.sum(W1**2) + np.sum(W2**2))
    return data_loss + reg

# ─────────────────────────────────────────────────────────────────────────────
# 4. PSO TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def pso_train(X_tr, y_tr, X_val, y_val, hidden=10,
              n_particles=60, max_iter=400,
              w=0.6, c1=1.4, c2=1.6):
    """
    Train CIPN weights using Particle Swarm Optimization.
    Returns best_params, val_mse_history.
    """
    n_params = INPUT_DIM * hidden + hidden + OUTPUT_DIM * hidden + OUTPUT_DIM
    
    # Initialise swarm with Xavier-like scaling
    scale = np.sqrt(2.0 / (INPUT_DIM + hidden))
    pos = np.random.randn(n_particles, n_params) * scale
    vel = np.random.randn(n_particles, n_params) * scale * 0.1
    pbest_pos = pos.copy()
    pbest_fit = np.array([mse_loss(p, hidden, X_tr, y_tr) for p in pos])
    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    
    val_hist = []
    for it in range(max_iter):
        w_cur = w - (w - 0.4) * it / max_iter   # linearly decay inertia
        for k in range(n_particles):
            r1, r2 = np.random.rand(n_params), np.random.rand(n_params)
            vel[k] = (w_cur * vel[k]
                      + c1 * r1 * (pbest_pos[k] - pos[k])
                      + c2 * r2 * (gbest_pos - pos[k]))
            vel[k] = np.clip(vel[k], -1.0, 1.0)
            pos[k] += vel[k]
            fit = mse_loss(pos[k], hidden, X_tr, y_tr)
            if fit < pbest_fit[k]:
                pbest_fit[k] = fit
                pbest_pos[k] = pos[k].copy()
        gbest_idx = np.argmin(pbest_fit)
        gbest_pos = pbest_pos[gbest_idx].copy()
        val_mse = mse_loss(gbest_pos, hidden, X_val, y_val)
        val_hist.append(val_mse)
    return gbest_pos, val_hist, hidden

def decode_params(params, hidden):
    H = hidden
    w_split = INPUT_DIM * H
    b_split = w_split + H
    W1 = params[:w_split].reshape(H, INPUT_DIM)
    b1 = params[w_split:b_split]
    W2 = params[b_split:b_split + H].reshape(OUTPUT_DIM, H)
    b2 = params[b_split + H:]
    return W1, b1, W2, b2

def predict(params, hidden, X):
    W1, b1, W2, b2 = decode_params(params, hidden)
    pred_s = forward(X, W1, b1, W2, b2)
    # Inverse scale and clip to physical [0, 1]
    pred = scaler_y.inverse_transform(pred_s.reshape(-1,1)).ravel()
    pred = np.clip(pred, 0.0, 1.0)
    # Re-scale back for internal use
    pred_s_clipped = scaler_y.transform(pred.reshape(-1,1)).ravel()
    return pred_s_clipped

# ─────────────────────────────────────────────────────────────────────────────
# 5. NEURON SEARCH (Fig. 8 equivalent)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  PSO-CIPN: Normal Venturi Surrogate Modelling")
print("=" * 60)
print("\n[1/5] Searching optimal hidden layer size (5-fold CV) ...")

from sklearn.model_selection import KFold

neuron_candidates = [4, 6, 8, 10, 12, 15]
mse_results = {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for n_neu in neuron_candidates:
    fold_mses = []
    for fold, (tr_i, va_i) in enumerate(kf.split(X_scaled)):
        Xf_tr, yf_tr = X_scaled[tr_i], y_scaled[tr_i]
        Xf_va, yf_va = X_scaled[va_i], y_scaled[va_i]
        bp, _, _ = pso_train(Xf_tr, yf_tr, Xf_va, yf_va,
                              hidden=n_neu, n_particles=40, max_iter=300)
        fold_mses.append(mse_loss(bp, n_neu, Xf_va, yf_va))
    cv_mse = np.mean(fold_mses)
    mse_results[n_neu] = (cv_mse, None)   # best_p set in final training
    print(f"   Neurons={n_neu:2d}  5-Fold CV MSE={cv_mse:.6f}")

best_neurons = min(mse_results, key=lambda k: mse_results[k][0])
print(f"\n   → Optimal neurons: {best_neurons}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. FINAL TRAINING with optimal neurons
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[2/5] Final PSO training (neurons={best_neurons}, iter=500) ...")
best_params, val_hist, HIDDEN = pso_train(
    X_tr, y_tr, X_val, y_val,
    hidden=best_neurons, n_particles=50, max_iter=500
)

# Predictions (inverse-scaled)
y_tr_pred_s  = predict(best_params, HIDDEN, X_tr)
y_val_pred_s = predict(best_params, HIDDEN, X_val)
y_te_pred_s  = predict(best_params, HIDDEN, X_te)

y_tr_pred  = scaler_y.inverse_transform(y_tr_pred_s.reshape(-1,1)).ravel()
y_val_pred = scaler_y.inverse_transform(y_val_pred_s.reshape(-1,1)).ravel()
y_te_pred  = scaler_y.inverse_transform(y_te_pred_s.reshape(-1,1)).ravel()
y_tr_true  = scaler_y.inverse_transform(y_tr.reshape(-1,1)).ravel()
y_val_true = scaler_y.inverse_transform(y_val.reshape(-1,1)).ravel()
y_te_true  = scaler_y.inverse_transform(y_te.reshape(-1,1)).ravel()

train_r2 = r2_score(y_tr_true, y_tr_pred)
val_r2   = r2_score(y_val_true, y_val_pred)
test_r2  = r2_score(y_te_true, y_te_pred)
train_mse = mean_squared_error(y_tr_true, y_tr_pred)
test_mse  = mean_squared_error(y_te_true, y_te_pred)

print(f"   Train R²={train_r2:.4f}  MSE={train_mse:.6f}")
print(f"   Val   R²={val_r2:.4f}")
print(f"   Test  R²={test_r2:.4f}  MSE={test_mse:.6f}")

# Relative errors on test set
rel_errors_test = np.abs((y_te_true - y_te_pred) / (y_te_true + 1e-9)) * 100
print(f"   Test  Mean |RelErr|={rel_errors_test.mean():.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 7. PDP & ICEP ANALYSIS (Fig. 11/14 equivalent)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/5] Computing PDP & ICEP ...")

def latin_hypercube_sample(n_samples, bounds_list):
    """LHS sampling over normalised [0,1] range, then map to real bounds."""
    n_vars = len(bounds_list)
    result = np.zeros((n_samples, n_vars))
    for j in range(n_vars):
        perm = np.random.permutation(n_samples)
        result[:, j] = (perm + np.random.rand(n_samples)) / n_samples
    # Map to actual bounds
    for j, (lo, hi) in enumerate(bounds_list):
        result[:, j] = result[:, j] * (hi - lo) + lo
    return result

bounds_list = [BOUNDS[k] for k in param_keys]
lhs_real = latin_hypercube_sample(200, bounds_list)   # shape (200, 3)
lhs_scaled = scaler_X.transform(lhs_real)

def pdp(param_idx, n_grid=50):
    lo, hi = bounds_list[param_idx]
    grid = np.linspace(lo, hi, n_grid)
    grid_s = (grid - scaler_X.data_min_[param_idx]) / (scaler_X.data_max_[param_idx] - scaler_X.data_min_[param_idx])
    avg_preds = []
    for g in grid_s:
        Xmod = lhs_scaled.copy()
        Xmod[:, param_idx] = g
        preds_s = predict(best_params, HIDDEN, Xmod)
        preds = scaler_y.inverse_transform(preds_s.reshape(-1,1)).ravel()
        avg_preds.append(np.mean(preds))
    return grid, np.array(avg_preds)

def icep(param_idx, n_grid=50):
    lo, hi = bounds_list[param_idx]
    grid = np.linspace(lo, hi, n_grid)
    grid_s = (grid - scaler_X.data_min_[param_idx]) / (scaler_X.data_max_[param_idx] - scaler_X.data_min_[param_idx])
    all_lines = []
    for row in lhs_scaled:
        line = []
        for g in grid_s:
            Xmod = row.copy()
            Xmod[param_idx] = g
            pred_s = predict(best_params, HIDDEN, Xmod.reshape(1,-1))
            pred = scaler_y.inverse_transform(pred_s.reshape(-1,1)).ravel()[0]
            line.append(pred)
        all_lines.append(line)
    return grid, np.array(all_lines)

pdp_data, icep_data = {}, {}
for i in range(3):
    pdp_data[i] = pdp(i)
    icep_data[i] = icep(i)
    print(f"   Computed PDP/ICEP for {param_keys[i]}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. PSO OPTIMISATION  (maximise Vapor Fraction)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/5] PSO Optimisation → Maximise Vapor Fraction ...")

def objective_neg(x_real):
    """Negative VF (we minimise, PSO minimises by convention)."""
    x_s = scaler_X.transform(x_real.reshape(1,-1))
    vf_s = predict(best_params, HIDDEN, x_s)
    vf = scaler_y.inverse_transform(vf_s.reshape(-1,1)).ravel()[0]
    return -vf

def pso_optimise(n_particles=60, max_iter=400, w=0.7, c1=1.5, c2=1.5):
    lo = np.array([b[0] for b in bounds_list])
    hi = np.array([b[1] for b in bounds_list])
    pos = lo + np.random.rand(n_particles, 3) * (hi - lo)
    vel = np.zeros_like(pos)
    pbest_pos = pos.copy()
    pbest_fit = np.array([objective_neg(p) for p in pos])
    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    
    for _ in range(max_iter):
        for k in range(n_particles):
            r1 = np.random.rand(3)
            r2 = np.random.rand(3)
            vel[k] = (w * vel[k]
                      + c1*r1*(pbest_pos[k] - pos[k])
                      + c2*r2*(gbest_pos - pos[k]))
            pos[k] = np.clip(pos[k] + vel[k], lo, hi)
            fit = objective_neg(pos[k])
            if fit < pbest_fit[k]:
                pbest_fit[k] = fit
                pbest_pos[k] = pos[k].copy()
        gbest_idx = np.argmin(pbest_fit)
        gbest_pos = pbest_pos[gbest_idx].copy()
    return gbest_pos, -pbest_fit[gbest_idx]

opt_params, opt_vf = pso_optimise()
print(f"\n   Optimal Geometry (maximises Vapor Fraction):")
for k, v in zip(param_keys, opt_params):
    print(f"   {k:8s} = {v:.3f}  (range {BOUNDS[k][0]:.1f} – {BOUNDS[k][1]:.1f})")
print(f"   Predicted VF = {opt_vf:.4f}")

# Compare with baseline (α=80, β=8, Lth=4.65 → VF=0.33 from yellow rows)
baseline = np.array([80.0, 8.0, 4.65])
bl_s = scaler_X.transform(baseline.reshape(1,-1))
bl_vf = scaler_y.inverse_transform(predict(best_params, HIDDEN, bl_s).reshape(-1,1)).ravel()[0]
improvement = opt_vf / max(bl_vf, 1e-6)
print(f"\n   Baseline VF  = {bl_vf:.4f}  (α=80°, β=8°, Lth=4.65mm)")
print(f"   Improvement  = {improvement:.2f}× over baseline")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/5] Generating plots ...")

BLUE   = "#1565C0"
GREEN  = "#2E7D32"
ORANGE = "#E65100"
GREY   = "#B0BEC5"
BG     = "#FAFAFA"

# ── Fig 1: Neuron MSE search ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4), facecolor=BG)
ax.set_facecolor(BG)
ns = list(mse_results.keys())
ms = [mse_results[n][0] for n in ns]
ax.plot(ns, ms, "o-", color=BLUE, lw=2, ms=7)
ax.axvline(best_neurons, color=ORANGE, ls="--", lw=1.5, label=f"Optimal = {best_neurons}")
ax.set_xlabel("Number of Hidden Neurons", fontsize=12)
ax.set_ylabel("Validation MSE", fontsize=12)
ax.set_title("CIPN: Neuron Search (Fig. 8 equivalent)", fontsize=13, fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig1_neuron_search.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 2: Training convergence ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4), facecolor=BG)
ax.set_facecolor(BG)
ax.plot(val_hist, color=BLUE, lw=1.5)
ax.set_xlabel("PSO Iteration", fontsize=12)
ax.set_ylabel("Validation MSE", fontsize=12)
ax.set_title("PSO Training Convergence", fontsize=13, fontweight="bold")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/fig2_convergence.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 3: Parity & Error plots (Fig. 9/10 equivalent) ───────────────────────
fig = plt.figure(figsize=(13, 5), facecolor=BG)
fig.suptitle("CIPN Model: Prediction Quality (Vapor Fraction)", fontsize=13, fontweight="bold")
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

# Parity (train+val)
ax1 = fig.add_subplot(gs[0])
ax1.set_facecolor(BG)
all_true = np.concatenate([y_tr_true, y_val_true])
all_pred = np.concatenate([y_tr_pred, y_val_pred])
lo_, hi_ = all_true.min()*0.95, all_true.max()*1.05
ax1.scatter(y_tr_true, y_tr_pred, c=BLUE, s=25, alpha=0.7, label="Train")
ax1.scatter(y_val_true, y_val_pred, c=GREEN, s=40, marker="D", alpha=0.9, label="Val")
ax1.plot([lo_, hi_], [lo_, hi_], "k--", lw=1)
ax1.fill_between([lo_, hi_],
                 [lo_*1.05, hi_*1.05],
                 [lo_*0.95, hi_*0.95],
                 alpha=0.08, color=BLUE, label="±5%")
ax1.set_xlabel("CFD Vapor Fraction"); ax1.set_ylabel("CIPN Predicted VF")
ax1.set_title(f"Parity Plot\n(R²={train_r2:.3f} train, {val_r2:.3f} val)")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

# Error histogram – train
ax2 = fig.add_subplot(gs[1])
ax2.set_facecolor(BG)
re_tr = (y_tr_pred - y_tr_true) / (y_tr_true + 1e-9) * 100
ax2.hist(re_tr, bins=12, color=BLUE, edgecolor="white", alpha=0.85)
ax2.axvline(0, color="k", lw=1)
ax2.set_xlabel("Relative Error (%)"); ax2.set_ylabel("Count")
ax2.set_title("Train Relative Error Distribution")
ax2.grid(alpha=0.3)

# Error box – test
ax3 = fig.add_subplot(gs[2])
ax3.set_facecolor(BG)
re_te = (y_te_pred - y_te_true) / (y_te_true + 1e-9) * 100
bp = ax3.boxplot(re_te, patch_artist=True,
                 boxprops=dict(facecolor=GREEN, alpha=0.7),
                 medianprops=dict(color="white", lw=2))
ax3.axhline(0, color="k", lw=1)
ax3.set_xticklabels(["Test Set"])
ax3.set_ylabel("Relative Error (%)")
ax3.set_title(f"Test Relative Error\n(mean={re_te.mean():.1f}%)")
ax3.grid(alpha=0.3, axis="y")

plt.savefig("/home/claude/fig3_parity_error.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 4: PDP & ICEP  (Fig. 11/14 equivalent) ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor=BG)
fig.suptitle("PDP & ICEP: Effect of Shape Parameters on Vapor Fraction",
             fontsize=13, fontweight="bold", y=1.01)

for i, ax in enumerate(axes):
    ax.set_facecolor(BG)
    grid, icep_lines = icep_data[i]
    _, pdp_line = pdp_data[i]
    
    for line in icep_lines:
        ax.plot(grid, line, color=GREY, lw=0.6, alpha=0.5)
    ax.plot(grid, pdp_line, color=BLUE, lw=2.5, label="PDP", zorder=5)
    
    # Mark optimum
    if i == 0:
        ax.axvline(opt_params[0], color=ORANGE, ls="--", lw=1.5,
                   label=f"Opt α={opt_params[0]:.1f}°")
    elif i == 1:
        ax.axvline(opt_params[1], color=ORANGE, ls="--", lw=1.5,
                   label=f"Opt β={opt_params[1]:.1f}°")
    else:
        ax.axvline(opt_params[2], color=ORANGE, ls="--", lw=1.5,
                   label=f"Opt Lth={opt_params[2]:.1f}mm")
    
    ax.set_xlabel(param_names[i], fontsize=10)
    ax.set_ylabel("Vapor Fraction", fontsize=10)
    ax.set_title(f"({chr(97+i)}) {param_keys[i]}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/home/claude/fig4_pdp_icep.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 5: 2D PDP interaction (Fig. 12 equivalent) ───────────────────────────
pairs = [(0,1,"α","β"), (0,2,"α","Lth"), (1,2,"β","Lth")]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor=BG)
fig.suptitle("2D PDP: Parameter Interaction on Vapor Fraction",
             fontsize=13, fontweight="bold")

for ax, (i, j, ln1, ln2) in zip(axes, pairs):
    n_grid = 30
    lo_i, hi_i = bounds_list[i]
    lo_j, hi_j = bounds_list[j]
    g1 = np.linspace(lo_i, hi_i, n_grid)
    g2 = np.linspace(lo_j, hi_j, n_grid)
    G1, G2 = np.meshgrid(g1, g2)
    Z = np.zeros_like(G1)
    
    for ri in range(n_grid):
        for ci in range(n_grid):
            Xmod = lhs_real.copy()  # shape (200,3)
            Xmod[:, i] = G1[ri, ci]
            Xmod[:, j] = G2[ri, ci]
            Xmod_s = scaler_X.transform(Xmod)
            preds_s = predict(best_params, HIDDEN, Xmod_s)
            preds = scaler_y.inverse_transform(preds_s.reshape(-1,1)).ravel()
            Z[ri, ci] = np.mean(preds)
    
    cont = ax.contourf(G1, G2, Z, 20, cmap="RdBu_r")
    plt.colorbar(cont, ax=ax, label="VF")
    ax.set_xlabel(param_names[i], fontsize=9)
    ax.set_ylabel(param_names[j], fontsize=9)
    ax.set_title(f"({chr(97+pairs.index((i,j,ln1,ln2)))}) {ln1}–{ln2} interaction",
                 fontsize=11, fontweight="bold")
    # Mark optimum
    ax.plot(opt_params[i], opt_params[j], "w*", ms=12, label="Optimal")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("/home/claude/fig5_2d_pdp.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 6: Optimisation summary ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=BG)
ax.set_facecolor(BG)
categories = param_names
baseline_vals = [80, 8, 4.65]
opt_vals = opt_params.tolist()

x = np.arange(len(categories))
w = 0.35
b1 = ax.bar(x - w/2, baseline_vals, w, label="Baseline", color=GREY, edgecolor="white")
b2 = ax.bar(x + w/2, opt_vals,      w, label="Optimal",  color=BLUE, edgecolor="white", alpha=0.85)

ax.set_ylabel("Parameter Value")
ax.set_title(f"Baseline vs Optimal Geometry\n"
             f"VF: {bl_vf:.3f} → {opt_vf:.3f}  ({improvement:.2f}× improvement)",
             fontsize=12, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(["α (°)", "β (°)", "Lth (mm)"], fontsize=10)
ax.legend()
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("/home/claude/fig6_optimisation.png", dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 10.  SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  RESULTS SUMMARY")
print("="*60)
print(f"  CIPN  hidden neurons : {best_neurons}")
print(f"  Train R²             : {train_r2:.4f}")
print(f"  Val   R²             : {val_r2:.4f}")
print(f"  Test  R²             : {test_r2:.4f}")
print(f"  Test mean |RelErr|   : {rel_errors_test.mean():.2f}%")
print(f"\n  Optimal Venturi (PSO):")
for k, v in zip(param_keys, opt_params):
    print(f"    {k:8s} = {v:.3f}")
print(f"  Predicted VF (opt)   : {opt_vf:.4f}")
print(f"  Baseline VF          : {bl_vf:.4f}")
print(f"  Improvement          : {improvement:.2f}×")
print("="*60)
print("\n  Figures saved: fig1–fig6 in /home/claude/")
