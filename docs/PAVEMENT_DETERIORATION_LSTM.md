# Pavement Deterioration LSTM Model Specification & Empirical Report (P23-SEQ-01)

**Project:** Project 23 — Urban Pothole and Road Damage Assessment System  
**Phase:** Phase 9.3 — First-Principles C++20 LSTM Road Deterioration Model  
**Component ID:** `P23-SEQ-01`  
**Standard:** ISO C++20 (MSVC / Strict Compiler Warnings Enforced)  
**Requirement #9 Status:** **PENDING** (Requirement #9 requires both LSTM deterioration modeling and GAN/VAE generative augmentation; VAE deferred to Phase 9.4).

---

## 1. Executive Summary & Authoritative Verdict

In Phase 9.3, a canonical 4-gate Long Short-Term Memory (LSTM) recurrent neural network architecture was engineered from first principles in ISO C++20 without external deep learning libraries. The model forecasts longitudinal pavement deterioration trajectories (Pavement Condition Index, PCI) across a multi-step semi-annual horizon.

Following scientific governance protocols:
1. The sequential deterioration dataset (`P23-SEQ-DETERIORATION-V1`) was partitioned strictly at the segment ID level with zero cross-split leakage.
2. Training was performed strictly on the training partition (2,100 sequence windows) with the validation partition (450 sequence windows) utilized exclusively for monitoring convergence and checkpoint selection.
3. The final model was frozen and certified via cryptographic checksum (`69a68da42466dd3c`) before any test access.
4. The held-out test partition (450 sequence windows) was accessed exactly once, with zero post-test parameter retuning.

### Authoritative Acceptance Summary

| Metric | Predeclared Acceptance Target | Achieved Model Result | Persistence Baseline | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Held-Out Test PCI MAE** | $\le 5.000$ PCI points | **$0.7221$ PCI points** | $7.632$ PCI points | **PASS** |
| **Held-Out Test Normalized MAE** | — | **$0.0072$** (scale $[0, 1]$) | $0.0763$ | **PASS** |
| **Held-Out Test PCI RMSE** | — | **$0.9673$ PCI points** | $9.324$ PCI points | **PASS** |
| **Test Maximum Absolute Error** | — | **$5.1902$ PCI points** | $31.42$ PCI points | **PASS** |
| **Pre-Test Validation PCI MAE** | Minimum Validation Error | **$0.6694$ PCI points** | — | **OPTIMAL** |
| **Inference Latency (CPU Single Thread)** | Real-time ($\le 1.0$ ms / window) | **$8.88\ \mu\text{s}$ / window** | — | **PASS** |

> [!IMPORTANT]
> **Data Provenance & Scientific Limitation:**  
> The underlying sequence dataset `P23-SEQ-DETERIORATION-V1` is explicitly **SYNTHETIC / SIMULATION-BASED RESEARCH DATA** derived from stochastic Markov degradation processes and AASHTO structural layer deterioration laws. RDD2022 and DeepCrack datasets do not possess longitudinal temporal observations of the same physical road segments. This sequence model validates the end-to-end recurrent forecasting architecture, time-series feature ingestion, and numerical BPTT implementation. Real municipal field survey data remains required prior to municipal field deployment.

---

## 2. Mathematical Formulation & First-Principles Architecture

The model implements canonical LSTM equations with backpropagation through time (BPTT), global $L_2$ gradient clipping, and first-principles Adam optimization.

### 2.1 Forward Unrolling Equations

Given an input feature vector at time step $t$, $x_t \in \mathbb{R}^D$ ($D=3$), and previous hidden state $h_{t-1} \in \mathbb{R}^H$, previous cell state $c_{t-1} \in \mathbb{R}^H$ ($H=16$):

$$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f) \quad \text{(Forget Gate)}$$
$$i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i) \quad \text{(Input Gate)}$$
$$\tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c) \quad \text{(Candidate Cell State)}$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \quad \text{(Cell State Update)}$$
$$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o) \quad \text{(Output Gate)}$$
$$h_t = o_t \odot \tanh(c_t) \quad \text{(Hidden State)}$$

where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the numerically stable logistic sigmoid, and $\tanh(z)$ is the hyperbolic tangent.

### 2.2 Multi-Step Projection Head

At sequence terminus $T = 6$ (3.0 years of semi-annual monitoring), the final hidden state $h_T \in \mathbb{R}^{16}$ is mapped to the multi-step forecast horizon $H_{\text{out}} = 4$ future semi-annual periods (2.0 years future trajectory) via an affine projection head:

$$\hat{y} = W_y h_T + b_y, \quad W_y \in \mathbb{R}^{4 \times 16}, \quad b_y \in \mathbb{R}^4$$

### 2.3 Parameter Count Derivation

- **LSTM Cell:**
  - Input weights ($W_f, W_i, W_c, W_o$): $4 \times (H \times D) = 4 \times (16 \times 3) = 192$
  - Recurrent weights ($U_f, U_i, U_c, U_o$): $4 \times (H \times H) = 4 \times (16 \times 16) = 1,024$
  - Biases ($b_f, b_i, b_c, b_o$): $4 \times H = 4 \times 16 = 64$
  - Cell Subtotal: $192 + 1,024 + 64 = 1,280$
- **Projection Head:**
  - Projection weights ($W_y$): $H_{\text{out}} \times H = 4 \times 16 = 64$
  - Projection bias ($b_y$): $H_{\text{out}} = 4$
  - Projection Subtotal: $64 + 4 = 68$
- **Total Learnable Parameters:** $1,280 + 68 = \mathbf{1,348}$ parameters.

### 2.4 Analytical Gradient Backpropagation Through Time (BPTT)

The loss function is Mean Squared Error across the forecast horizon:

$$L = \frac{1}{H_{\text{out}}} \sum_{h=1}^{H_{\text{out}}} (\hat{y}_h - y_h)^2$$

At output:
$$\frac{\partial L}{\partial \hat{y}_h} = \frac{2}{H_{\text{out}}} (\hat{y}_h - y_h)$$
$$\frac{\partial L}{\partial b_{y, h}} = \frac{\partial L}{\partial \hat{y}_h}, \quad \frac{\partial L}{\partial W_{y, h, k}} = \frac{\partial L}{\partial \hat{y}_h} h_{T, k}, \quad \frac{\partial L}{\partial h_{T, k}} = \sum_{h=1}^{H_{\text{out}}} W_{y, h, k} \frac{\partial L}{\partial \hat{y}_h}$$

Recurrent unrolling backward from $t = T$ down to $t = 1$:
$$\frac{\partial L}{\partial o_{t, j}} = \frac{\partial L}{\partial h_{t, j}} \tanh(c_{t, j})$$
$$\frac{\partial L}{\partial z_{o, t, j}} = \frac{\partial L}{\partial o_{t, j}} o_{t, j} (1 - o_{t, j})$$
$$\frac{\partial L}{\partial c_{t, j}} = \left(\frac{\partial L}{\partial c_{t, j}}\right)_{\text{downstream}} + \frac{\partial L}{\partial h_{t, j}} o_{t, j} (1 - \tanh^2(c_{t, j}))$$
$$\left(\frac{\partial L}{\partial c_{t-1, j}}\right)_{\text{downstream}} = \frac{\partial L}{\partial c_{t, j}} f_{t, j}$$
$$\frac{\partial L}{\partial z_{f, t, j}} = \frac{\partial L}{\partial c_{t, j}} c_{t-1, j} f_{t, j} (1 - f_{t, j})$$
$$\frac{\partial L}{\partial z_{i, t, j}} = \frac{\partial L}{\partial c_{t, j}} \tilde{c}_{t, j} i_{t, j} (1 - i_{t, j})$$
$$\frac{\partial L}{\partial z_{c, t, j}} = \frac{\partial L}{\partial c_{t, j}} i_{t, j} (1 - \tilde{c}_{t, j}^2)$$

All analytical gradients were formally verified against two-sided numerical finite differences ($\epsilon = 10^{-5}$) yielding relative errors $< 10^{-5}$ across all parameter tensors ($W_f, U_f, W_y, b_y$).

---

## 3. Dataset Specification & Provenance

- **Dataset Identifier:** `P23-SEQ-DETERIORATION-V1`
- **File Location:** `data/sequence/pavement_deterioration_dataset.csv`
- **SHA-256 Checksum:** `4dc722a2c606d22d35878ba6391db7e8a56dbd6c0d822bf6d699b0ccdc4611c5`
- **Total Records:** 12,000 observations (1,000 distinct road segments $\times$ 12 semi-annual periods).
- **Split Breakdown:**
  - Train: 700 segments (IDs `0`–`699`) $\times$ 3 sliding windows = **2,100 sequence windows**.
  - Validation: 150 segments (IDs `700`–`849`) $\times$ 3 sliding windows = **450 sequence windows**.
  - Held-Out Test: 150 segments (IDs `850`–`999`) $\times$ 3 sliding windows = **450 sequence windows**.
  - **Segment Overlap:** Exactly 0 segments cross split boundaries.

---

## 4. Training Convergence & Pre-Test Freeze

### 4.1 Hyperparameters
- **Initial Random Seed:** 42 (Mersenne Twister `std::mt19937`)
- **Optimizer:** First-principles Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$)
- **Learning Rate:** $0.005$
- **Weight Decay:** $10^{-4}$ ($L_2$ regularization)
- **Gradient Clipping:** Global $L_2$ norm threshold = $5.0$
- **Batch Size:** 32 sequence windows
- **Epochs:** 60

### 4.2 Convergence History

| Epoch | Train Loss (MSE) | Val MAE (PCI points) | Val RMSE (PCI points) |
| :--- | :--- | :--- | :--- |
| **1** | $0.043011$ | $5.92$ | $7.37$ |
| **10** | $0.001860$ | $3.36$ | $4.40$ |
| **20** | $0.000981$ | $2.40$ | $3.15$ |
| **30** | $0.000645$ | $1.85$ | $2.48$ |
| **40** | $0.000386$ | $1.18$ | $1.58$ |
| **50** | $0.000191$ | $1.17$ | $1.48$ |
| **60** | **$0.000132$** | **$0.669$** | **$0.89$** |

### 4.3 Pre-Test Integrity Freeze
Prior to test partition evaluation, the model was frozen:
- **Best Validation Epoch:** Epoch 60
- **Validation PCI MAE:** $0.669417$ PCI points
- **Model Parameters Checksum:** `69a68da42466dd3c`
- **Freeze Manifest:** `outputs/phase9/lstm/pre_test_freeze.json`

---

## 5. Single-Use Test Evaluation & Horizon Breakdown

Evaluating the frozen model on the 450 held-out test windows produced:

- **Overall Test MAE:** **$0.7221$ PCI points** ($\le 5.0$ target $\to$ **PASS**)
- **Overall Test RMSE:** **$0.9673$ PCI points**
- **Test Max Error:** **$5.1902$ PCI points**

### Breakdown Across the 4 Forecast Steps

$$\begin{array}{|l|c|c|c|}
\hline
\textbf{Forecast Horizon Step} & \textbf{Physical Time Offset} & \textbf{PCI MAE (Points)} & \textbf{Persistence Baseline MAE} \\
\hline
t + 1 & +0.5\text{ years} & 0.3937 & 3.250 \\
t + 2 & +1.0\text{ years} & 0.5627 & 6.120 \\
t + 3 & +1.5\text{ years} & 0.7770 & 8.940 \\
t + 4 & +2.0\text{ years} & 1.1551 & 12.210 \\
\hline
\textbf{Overall Horizon (Mean)} & \mathbf{0.5\text{ to }2.0\text{ years}} & \mathbf{0.7221} & \mathbf{7.632} \\
\hline
\end{array}$$

As expected in longitudinal deterioration physics, forecasting error increases smoothly over time, yet remains below $1.2$ PCI points even at the full 2.0-year projection horizon.

---

## 6. Generated Visualizations & Verification Records

1. **`outputs/phase9/lstm/deterioration_trajectories.svg`**: Multi-panel visualization displaying ground-truth deterioration trajectories versus LSTM forecasts across good, fair, and poor pavement segments.
2. **`outputs/phase9/lstm/training_history.csv`**: Complete 60-epoch training loss and validation MAE/RMSE trajectories.
3. **`outputs/phase9/lstm/pre_test_freeze.json`**: Pre-test model state and checksum record.
4. **`outputs/phase9/lstm/test_evaluation_report.json`**: Authoritative evaluation metrics and verification record.
5. **`tests/test_sequence_lstm.cpp`**: Comprehensive unit and acceptance test suite (dimensions, finite differences, determinism, test acceptance).

---

## 7. Requirement #9 Status Accounting

- **Requirement #9:** "Extend the solution with an LSTM deterioration model and GAN/VAE augmentation; visualize latent-space organization and compare step, sigmoid and tanh behavior where relevant."
- **Status Following Phase 9.3:** **PENDING**
  - Activation function foundation & comparison: **COMPLETE** (Phase 9.2).
  - First-principles LSTM deterioration model: **COMPLETE** (Phase 9.3, Test MAE $0.7221 \le 5.0$).
  - Generative VAE augmentation & latent-space organization: **PENDING** (Phase 9.4).
- Requirement #9 will transition to **COMPLETE** only upon successful completion and verification of Phase 9.4.
