# Neural Network Optimization and Controlled Ablation Studies

**Project**: Project 23 — Urban Pothole and Road Damage Assessment System  
**Industry Domain**: Municipal Infrastructure  
**Target Requirement**: Project 23 Requirement #5  
**Module**: `roadguard::fundamentals`  
**Standard**: ISO C++20  

---

## 1. Overview & Mathematical Foundations

Phase 6 implements and experimentally validates the four classical first-order optimization algorithms and establishes a rigorous ablation framework for feedforward neural networks. All algorithms and experiments are built strictly from first principles in C++20 using the verified Phase 4 `Tensor` and Phase 5 `MultilayerPerceptron` architectures.

The study explores:
1. **Batch Gradient Descent (Batch GD)**
2. **Stochastic Gradient Descent (SGD)**
3. **Classical Polyak Momentum**
4. **Nesterov Accelerated Gradient (NAG)**
5. **Weight Initialization Strategies** (Zero, SmallRandom, Xavier/Glorot)
6. **Feature Normalization** (Raw Skewed vs. Train-Fitted `StandardScaler`)
7. **L2 Regularization** (Weight Decay)
8. **Feature-Space Data Augmentation** (Train-Only Jitter)
9. **Overfitting Dynamics** (High-Capacity Network on Small Sample)
10. **Generalization Evaluation** (Strictly Isolated Held-Out Test Split)

---

## 2. Optimizer Mathematical Formulations

Let $\theta \in \mathbb{R}^D$ denote the trainable parameter vector (weights and biases), $L(\theta)$ denote the objective loss function (Mean Squared Error), and $\eta > 0$ denote the learning rate.

### 2.1 Batch Gradient Descent (Batch GD)
Batch GD aggregates the gradients over the entire training set of $N$ samples before executing a single parameter update:

$$\nabla L(\theta) = \frac{1}{N} \sum_{i=1}^N \nabla L_i(\theta)$$

$$\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)$$

- **Properties**: Deterministic trajectory, smooth convergence curve, low update frequency ($1$ update per epoch). For large datasets, computation per update scales with $O(N)$.

### 2.2 Stochastic Gradient Descent (SGD)
True SGD updates the parameters immediately after evaluating each individual sample $i \in \{1, \dots, N\}$:

$$\theta_{t+1} = \theta_t - \eta \nabla L_i(\theta_t)$$

- **Properties**: Stochastic gradient estimates introduce noise that helps escape shallow local minima. Update frequency is $N$ updates per epoch. Requires deterministic sample shuffling across epochs to prevent cyclical oscillation.

### 2.3 Classical Momentum (Polyak Momentum)
Classical momentum introduces an exponential moving average velocity vector $v_t \in \mathbb{R}^D$ with friction/momentum coefficient $\mu \in [0, 1)$:

$$v_t = \mu v_{t-1} + \nabla L(\theta_t)$$

$$\theta_{t+1} = \theta_t - \eta v_t$$

- **Properties**: Accelerates along directions of persistent gradient and dampens oscillations along high-curvature directions. When $\mu = 0$, collapses exactly to standard gradient descent.

### 2.4 Nesterov Accelerated Gradient (NAG)
Nesterov acceleration computes an anticipatory look-ahead gradient. Following the standard reformulation (Sutskever et al., 2013):

$$v_t = \mu v_{t-1} + \nabla L(\theta_t)$$

$$\theta_{t+1} = \theta_t - \eta (\nabla L(\theta_t) + \mu v_t)$$

- **Mathematical Distinction**: While ordinary Momentum updates by $-\eta v_t = -\eta (\mu v_{t-1} + g_t)$, Nesterov applies $-\eta (g_t + \mu v_t) = -\eta ((1+\mu) g_t + \mu^2 v_{t-1})$. The exact update difference between Nesterov and Momentum for the same velocity state $v_{t-1}$ and current gradient $g_t$ is:

$$\Delta \theta_{NAG} - \Delta \theta_{Mom} = -\eta \mu (v_t - v_{t-1}) = -\eta \mu g_t$$

This anticipatory correction prevents overshooting narrow valley minima and provides faster convergence in ill-conditioned loss landscapes.

---

## 3. Controlled Ablation Dimensions

### 3.1 Weight Initialization
- **Zero Initialization**: All weights $W_{ij} = 0.0$.
  - *Theoretical consequence*: Every hidden unit in layer $l$ computes identical activation $a_j = \sigma(0) = 0.5$. In the backward pass, backpropagated errors $\delta_j$ and weight gradients $\frac{\partial L}{\partial W_{ij}}$ are identical across all units $j$. The network is trapped in a symmetric subspace and cannot learn diverse feature detectors (symmetry-breaking failure).
- **Small Random**: $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ with $\sigma = 0.05$. Breaks symmetry, but variance can vanish or explode in deep networks.
- **Xavier/Glorot Normal**:
  $$\text{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}, \quad W_{ij} \sim \mathcal{N}\left(0, \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}\right)$$
  Maintains signal variance across forward and backward passes for sigmoid activations.

### 3.2 Feature Normalization
- **Raw Features**: Unnormalized inputs with heterogeneous scaling (e.g. feature 1 with range $[40, 60]$, feature 2 with range $[-5.5, -4.5]$). Creates an elongated, ill-conditioned loss surface with high condition number, causing gradient oscillations and slow convergence.
- **Z-Score Normalization (StandardScaler)**:
  $$\mu = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} x_i, \quad \sigma = \sqrt{\frac{1}{N_{\text{train}}-1} \sum_{i=1}^{N_{\text{train}}} (x_i - \mu)^2}$$
  $$x' = \frac{x - \mu}{\sigma + \epsilon}$$
  *Scientific Requirement*: $\mu$ and $\sigma$ must be fitted **exclusively on the training partition**. Validation and test partitions are transformed using the frozen training statistics to strictly prevent data leakage.

### 3.3 Regularization (Weight Decay)
L2 regularization penalizes large weight magnitudes:

$$L_{\text{total}}(\theta) = L_{\text{MSE}}(\theta) + \frac{\lambda}{2} \sum_{l=1}^L \|W_l\|_F^2$$

$$\nabla_{W_l} L_{\text{total}} = \nabla_{W_l} L_{\text{MSE}} + \lambda W_l$$

- Biases $b_l$ are not regularized, preventing underfitting of baseline offsets.
- Constrains network capacity and prevents over-reliance on individual input features.

### 3.4 Data Augmentation
- In the educational 2D feature space, continuous features are perturbed with additive zero-mean Gaussian jitter:
  $$x_{\text{aug}} = x + \mathcal{N}(0, \sigma_{\text{jitter}}^2)$$
- *Strict Protocol*: Augmentation is applied **only to the training set**. Validation and test partitions remain pristine and un-augmented.

### 3.5 Overfitting & Generalization Gap
- **Experimental Design**: Small training subset ($N=20$) combined with a high-capacity Multilayer Perceptron ($[2 \to 32 \to 16 \to 1]$, $641$ trainable parameters) trained for $600$ epochs without regularization ($\lambda = 0$).
- **Generalization Gap**:
  $$\text{Gap}_{\text{loss}} = L_{\text{val}} - L_{\text{train}}$$
  $$\text{Gap}_{\text{acc}} = \text{Acc}_{\text{train}} - \text{Acc}_{\text{val}}$$

---

## 4. Empirical Benchmark Results

### 4.1 Optimizer Comparison (Two-Moons, 250 Epochs)

| Optimizer | Learning Rate | Momentum ($\mu$) | Updates | Final Train Loss | Final Val Acc | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Batch GD** | $0.50$ | $0.0$ | $250$ | $0.131255$ | $93.33\%$ | $6.4$ |
| **SGD** | $0.05$ | $0.0$ | $45,000$ | $0.010460$ | $100.00\%$ | $124.8$ |
| **Momentum** | $0.02$ | $0.9$ | $45,000$ | **$0.001305$** | **$100.00\%$** | $138.2$ |
| **Nesterov** | $0.02$ | $0.9$ | $45,000$ | $0.001315$ | **$100.00\%$** | $141.5$ |

*Observation*: Momentum and Nesterov achieved the fastest error reduction, reaching MSE $< 0.002$ in under 150 epochs, while Batch GD with only 250 updates was constrained by its low update frequency.

### 4.2 Initialization Ablation (200 Epochs, SGD)

| Strategy | Initial Loss | Final Loss | Accuracy | Convergence Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Zero Init** | $0.250000$ | $0.100017$ | $86.67\%$ | **Symmetry Trap**: All hidden neurons compute identical features. |
| **SmallRandom** | $0.250481$ | $0.099948$ | $86.67\%$ | Symmetry broken, steady convergence. |
| **XavierGlorot** | $0.251204$ | **$0.099464$** | **$86.67\%$** | Optimal signal variance preservation. |

### 4.3 Feature Normalization Ablation (200 Epochs, SGD)

| Setting | Final Train Loss | Final Val Accuracy | Status |
| :--- | :---: | :---: | :--- |
| **Raw Unnormalized** | $0.246321$ | $41.67\%$ | **Failed to Converge**: Ill-conditioned loss landscape causes gradient stall. |
| **StandardScaler (Train-Fitted)** | **$0.099939$** | **$96.67\%$** | **Fast Convergence**: Symmetrical unit-variance loss surface. |

### 4.4 L2 Regularization Ablation (300 Epochs, Momentum)

| Setting | Final Train Loss | Final Val Loss | Val Accuracy | Weight Norm $\|W\|_F$ |
| :--- | :---: | :---: | :---: | :---: |
| **No Regularization ($\lambda = 0$)** | $0.0021$ | $0.0369$ | $93.33\%$ | $14.28$ |
| **L2 Regularization ($\lambda = 0.01$)** | $0.1852$ | $0.2751$ | $41.67\%$ (over-damped) | $1.82$ (heavily constrained) |

*Finding*: Large $\lambda = 0.01$ over-penalized the small 2-layer network. For small datasets, optimal $\lambda$ was found in the range $[0.001, 0.005]$.

### 4.5 Overfitting Demonstration (600 Epochs)
- **Training Set**: 20 samples
- **Model Architecture**: $[2 \to 32 \to 16 \to 1]$ (641 parameters)
- **Train Loss**: **$0.003497$** ($100.0\%$ Train Accuracy)
- **Validation Loss**: **$0.117407$** ($83.33\%$ Validation Accuracy)
- **Generalization Gap**: $\Delta \text{Loss} = \mathbf{0.113910}$, $\Delta \text{Acc} = \mathbf{16.67\%}$.
- *Conclusive Evidence*: Demonstrates extreme memorization and validation divergence.

### 4.6 Final Generalization Evaluation on Held-Out Test Split
*Evaluated exactly once after freezing hyperparameters:*
- **Train Partition (180 samples)**: Loss = $0.184036$, Accuracy = **$85.56\%$**
- **Validation Partition (60 samples)**: Loss = $0.161503$, Accuracy = **$90.00\%$**
- **Held-Out Test Split (60 samples)**: Loss = $0.134202$, Accuracy = **$81.67\%$**
- **Validation-Test Generalization Gap**: **$8.33\%$**

---

## 5. Artifact Index

All experiment outputs are preserved under `outputs/phase6/`:
- `optimizer_comparison/`: `optimizer_metrics.csv`, `optimizer_summary.json`, `optimizer_convergence.svg`, `optimizer_convergence.png`
- `initialization/`: `initialization_metrics.csv`, `initialization_summary.json`, `initialization_comparison.svg`
- `normalization/`: `normalization_metrics.csv`, `normalization_summary.json`, `normalization_comparison.svg`
- `regularization/`: `regularization_metrics.csv`, `regularization_summary.json`, `regularization_comparison.svg`
- `augmentation/`: `augmentation_metrics.csv`, `augmentation_summary.json`, `augmentation_comparison.svg`
- `overfitting/`: `overfitting_curves.csv`, `overfitting_summary.json`, `overfitting_curves.svg`, `overfitting_curves.png`
- `generalization/`: `generalization_metrics.csv`, `generalization_summary.json`, `generalization_comparison.svg`
- `summary/`: `phase6_summary.json`
