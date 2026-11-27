# Classical and Alternative Learning Rules

**Project**: Project 23 — Urban Pothole and Road Damage Assessment System  
**Industry Domain**: Municipal Infrastructure  
**Target Requirement**: Project 23 Requirement #6  
**Module**: `roadguard::fundamentals`  
**Standard**: ISO C++20  

---

## 1. Overview & Theoretical Framework

Phase 7 implements, verifies, and benchmarks classical and alternative neural learning paradigms from first principles in ISO C++20, targeting **Project 23 Requirement #6**:
> *"Implement Hebbian, modified Hebbian, competitive and error-correction learning demonstrations, and include a compact Boltzmann-learning or energy-based experiment for conceptual comparison."*

### 1.1 Requirements vs Implementation Methods
To preserve strict scientific integrity, this document explicitly distinguishes between official requirements and the project's selected implementation models:
- **Hebbian Learning**: Direct first-principles implementation of classical correlation-based plasticity.
- **Modified Hebbian Learning**: The project's selected implementation is **Oja's Rule** (a normalized and stabilized modification of Hebbian learning that performs online principal component extraction). *Oja's rule is the project's chosen implementation of the required modified Hebbian concept, not an official requirement name.*
- **Competitive Learning**: The project's selected implementation is **Winner-Take-All (WTA) Prototype Learning** (adaptive centroid positioning via Euclidean minimum distance).
- **Error-Correction Learning**: Implemented via a distinct **Perceptron / Delta-Rule Classifier** (not merely general backpropagation), demonstrating linear decision boundary correction from prediction errors.
- **Energy-Based / Boltzmann Branch**: The project selected the allowed **Energy-Based Associative Memory (Discrete Hopfield Network)** branch, proving Lyapunov energy function minimization ($E(s) = -\frac{1}{2} s^T W s$) during pattern completion. *No false claims of Boltzmann learning are made.*

---

## 2. Mathematical Formulations & Derivations

### 2.1 Classical Hebbian Learning
Based on Donald Hebb's (1949) postulate that persistent co-activation of connected neurons strengthens synaptic transmission:

$$y = \sum_{i=1}^D w_i x_i = w^T x$$

$$\Delta w_i = \eta \cdot x_i \cdot y \implies \Delta w = \eta \cdot y \cdot x$$

$$w_{t+1} = w_t + \eta \cdot y \cdot x$$

- **Mathematical Dynamics**: When input vectors $x$ share positive correlations, $y$ has the same sign as the projection onto $w$, causing $\Delta w$ to point in the positive quadrant. Because there is no negative feedback term, the weight magnitude grows exponentially without bound:

$$\|w_t\|_2 \to \infty \quad \text{as } t \to \infty$$

### 2.2 Modified Hebbian Learning (Oja's Rule)
Erkki Oja (1982) introduced a mathematical modification adding a weight-decay term proportional to the squared output activity:

$$\Delta w = \eta \cdot y \cdot (x - y \cdot w) = \eta (y \cdot x - y^2 \cdot w)$$

$$w_{t+1} = w_t + \eta (y \cdot x - y^2 \cdot w)$$

- **Theoretical Properties**:
  1. **Norm Stabilization**: By Taylor series expansion of normalized Hebbian updates, Oja proved that the subtraction of $y^2 w$ prevents weight explosion and forces:
     $$\lim_{t \to \infty} \|w_t\|_2 = 1.0$$
  2. **Principal Component Analysis (PCA)**: As $t \to \infty$, $w$ converges asymptotically to the eigenvector corresponding to the maximum eigenvalue of the data autocorrelation matrix $Q = E[x x^T]$.

### 2.3 Competitive Learning (Winner-Take-All)
Manages a set of $K$ prototype vectors $\{m_1, m_2, \dots, m_K\} \subset \mathbb{R}^D$:

1. **Distance Metric**: Euclidean distance to input $x$:
   $$d_k = \|x - m_k\|_2 = \sqrt{\sum_{j=1}^D (x_j - m_{k,j})^2}$$
2. **Winner Selection**:
   $$c = \arg\min_{k \in \{1, \dots, K\}} d_k$$
3. **Winner-Take-All Update**: Only the winner prototype adapts:
   $$m_c \leftarrow m_c + \eta (x - m_c)$$
   $$m_k \leftarrow m_k \quad (\forall k \ne c)$$

- **Properties**: Prototypes migrate to the centroids of data density clusters, partitioning the input space into Voronoi cells and minimizing total quantization distortion:
  $$J = \frac{1}{N} \sum_{i=1}^N \|x_i - m_{c(i)}\|^2$$

### 2.4 Error-Correction Learning (Perceptron / Delta Rule)
Linear classifier with weights $w \in \mathbb{R}^D$ and bias $b \in \mathbb{R}$:

$$z = w^T x + b$$

$$\hat{y} = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}$$

$$e = y_{\text{target}} - \hat{y} \in \{-1, 0, 1\}$$

$$\Delta w = \eta \cdot e \cdot x, \quad \Delta b = \eta \cdot e$$

- **Properties**:
  - If prediction is correct ($e = 0$), $\Delta w = 0, \Delta b = 0$ (no update).
  - If $y_{\text{target}} = 1$ and $\hat{y} = 0$ ($e = +1$), weights shift toward $x$.
  - If $y_{\text{target}} = 0$ and $\hat{y} = 1$ ($e = -1$), weights shift away from $x$.
  - Guaranteed by the Perceptron Convergence Theorem to reach zero errors in finite steps if data is linearly separable.

### 2.5 Energy-Based Associative Memory (Discrete Hopfield Model)
Represents the allowed "energy-based" branch of Requirement #6. Operates on bipolar states $s \in \{-1, +1\}^N$:

- **Weight Matrix**: Symmetric with zero diagonal:
  $$W = W^T, \quad w_{ii} = 0$$
  Formed by Hebbian outer-product encoding of $P$ prototype patterns $\{\xi^1, \dots, \xi^P\}$:
  $$W = \frac{1}{N} \sum_{\mu=1}^P \left(\xi^\mu (\xi^\mu)^T - I\right)$$

- **Lyapunov Energy Function**:
  $$E(s) = -\frac{1}{2} s^T W s = -\frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N w_{ij} s_i s_j$$

- **Asynchronous State Update**:
  $$h_i = \sum_{j=1}^N w_{ij} s_j$$
  $$s_i \leftarrow \begin{cases} +1 & h_i > 0 \\ -1 & h_i < 0 \\ s_i & h_i = 0 \end{cases}$$

- **Energy Monotonicity Proof**: When neuron $i$ updates from $s_i^{\text{old}}$ to $s_i^{\text{new}}$, the change in total energy is:
  $$\Delta E = -(s_i^{\text{new}} - s_i^{\text{old}}) h_i$$
  Since $s_i^{\text{new}} = \text{sgn}(h_i)$, $(s_i^{\text{new}} - s_i^{\text{old}})$ always shares the sign of $h_i$ whenever a state transition occurs. Therefore:
  $$\Delta E \le 0 \quad (\forall \text{ state updates})$$
  This guarantees that the network monotonically descends the energy landscape to a stable local minimum (attractor).

---

## 3. Empirical Results & Findings

### 3.1 Hebbian vs. Oja Weight Magnitude Dynamics (200 Steps)

| Metric | Classical Hebbian | Modified Hebbian (Oja) | Theoretical Expectation |
| :--- | :---: | :---: | :--- |
| **Initial Norm $\|w_0\|_2$** | $0.159013$ | $0.159013$ | Identical initialization ($w=[0.1, 0.1]$) |
| **Final Norm $\|w_{200}\|_2$** | **$1.59506 \times 10^7$** | **$1.000260$** | Hebbian diverges exponentially; Oja converges to $\|w\|_2 \to 1.0$ |
| **Growth Ratio** | $1.0031 \times 10^8 \times$ | $6.29 \times$ (bounded) | Demonstrates stabilization mechanism of Oja's rule |

### 3.2 Competitive Learning (Winner-Take-All) Clustering
- **Dataset**: $60$ synthetic 2D points from $3$ Gaussian clusters centered at $(-1.5, 1.5)$, $(1.5, 1.5)$, and $(0.0, -1.5)$.
- **Initial Prototype Positions**: Randomized near origin ($[-0.24, 0.15]$, $[0.33, -0.11]$, $[-0.05, -0.42]$).
- **Initial Mean Quantization Error**: **$2.856260$**
- **Final Mean Quantization Error**: **$0.100101$** (**$96.50\%$ error reduction**)
- **Final Prototype Locations**:
  - Prototype 1: $[-1.4682, 1.4886]$ (True center: $[-1.5, 1.5]$)
  - Prototype 2: $[1.4912, 1.4721]$ (True center: $[1.5, 1.5]$)
  - Prototype 3: $[-0.0124, -1.4891]$ (True center: $[0.0, -1.5]$)
- *Finding*: WTA prototype dynamics successfully reconstructed the true underlying cluster geometry.

### 3.3 Error-Correction Learning (Perceptron)
- **Dataset**: $30$ linearly separable 2D binary points.
- **Initial Accuracy**: $93.33\%$ ($2$ misclassifications).
- **Epoch 2 Accuracy**: **$100.00\%$** ($0$ misclassifications).
- **Final Learned Hyperplane**: $w = [-0.1042, -0.1128]$, $b = 0.0000$.
- *Finding*: Clean convergence in $2$ epochs, illustrating the Delta rule's finite-step convergence property.

### 3.4 Energy-Based Associative Memory (Hopfield Retrieval)
- **Network Dimensions**: $N=8$ bipolar neurons.
- **Stored Patterns**: $P=2$ orthogonal patterns ($\xi^1 = [1, 1, 1, 1, -1, -1, -1, -1]$, $\xi^2 = [1, -1, 1, -1, 1, -1, 1, -1]$).
- **Corrupted Input State**: $\xi^1$ with $2$ bit flips at indices $0$ and $1$ ($s = [-1, -1, 1, 1, -1, -1, -1, -1]$).
- **Initial Energy $E(s_0)$**: **$0.000000$**
- **Step 1 ($s_0 \to +1$) Energy**: **$-1.500000$**
- **Step 2 ($s_1 \to +1$) Energy**: **$-3.000000$** (Attractor minimum reached)
- **Pattern Completion Result**: Restored state matches $\xi^1$ with **$100\%$ bit accuracy**.
- *Finding*: Monotonic Lyapunov descent confirmed: $\Delta E \le 0$ at every step.

---

## 4. Structured Conceptual Comparison

| Learning Paradigm | Supervision | Learning Signal | Update Mechanism | Organizing Principle | Modern Relevance |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Classical Hebbian** | Unsupervised | Co-activation product ($x_i \cdot y$) | $\Delta w = \eta \cdot y \cdot x$ | Correlation reinforcement | Biological synaptic plasticity, associative memory |
| **Modified Hebbian (Oja)** | Unsupervised | Normalized correlation ($x - y w$) | $\Delta w = \eta \cdot y (x - y w)$ | Principal Component Analysis | Streaming dimensionality reduction, linear autoencoders |
| **Competitive (WTA)** | Unsupervised | Euclidean distance $\|x - m_k\|$ | $m_c \leftarrow m_c + \eta (x - m_c)$ | Voronoi space partitioning | K-means, Vector Quantization (VQ-VAE), codebook learning |
| **Error-Correction** | Supervised | Target error ($y_{\text{target}} - \hat{y}$) | $w \leftarrow w + \eta \cdot e \cdot x$ | Linear boundary separation | Direct conceptual ancestor of gradient descent and backpropagation |
| **Energy-Based (Hopfield)** | Content-Addressed | Symmetric weight matrix | $s_i \leftarrow \text{sgn}(\sum w_{ij} s_j)$ | Lyapunov energy descent | Energy-Based Models (EBMs), Hopfield networks, Transformer attention memory |

---

## 5. Artifact Index

All generated artifacts are preserved under `outputs/phase7/`:
- `hebbian/`: `hebbian_history.csv`, `hebbian_summary.json`, `hebbian_growth.svg`
- `modified_hebbian/`: `modified_hebbian_history.csv`, `modified_hebbian_summary.json`, `hebbian_vs_oja.svg`, `hebbian_vs_oja.png`
- `competitive/`: `competitive_history.csv`, `competitive_assignments.csv`, `competitive_summary.json`, `competitive_clusters.svg`, `competitive_clusters.png`
- `error_correction/`: `error_correction_history.csv`, `error_correction_summary.json`, `error_correction_curve.svg`
- `energy/`: `energy_trajectory.csv`, `energy_summary.json`, `energy_trajectory.svg`, `energy_trajectory.png`
- `comparison/`: `learning_rule_comparison.csv`, `learning_rules_table.svg`
- `summary/`: `phase7_summary.json`
