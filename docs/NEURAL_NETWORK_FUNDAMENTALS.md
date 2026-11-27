# Neural Network Fundamentals Specification
## Project 23 — Urban Pothole and Road Damage Assessment System
### Module 5: Neurons, MLP Baseline, Analytical Backpropagation, and Parameter Tracking

---

### 1. Purpose and Traceability
This document establishes the theoretical principles, architectural design, mathematical derivations, and verification protocols for the native C++20 **Neural Network Fundamentals Module** in **Project 23 (Urban Pothole and Road Damage Assessment System)**.

This module directly implements:
- **`problem.txt` Requirement #4**:
  > *"Implement McCulloch-Pitts and sigmoid neurons and a multilayer feed-forward baseline in C, C++ or Java, including backpropagation, loss computation and parameter-versus-hyperparameter tracking."*
- **`docs/SRS.md` Requirements**:
  - **NNF-007**: McCulloch-Pitts Neuron
  - **NNF-008**: Sigmoid & Activation Primitives
  - **NNF-009**: Multilayer Feed-Forward Baseline
  - **NNF-010**: Analytical Backpropagation
  - **NNF-011**: Loss Functions (MSE)
  - **NNF-012**: Parameter & Hyperparameter Tracking

---

### 2. McCulloch-Pitts Artificial Neuron (`NNF-007`)

#### 2.1 Mathematical Formulation
The McCulloch-Pitts (1943) neuron represents the foundational computational unit of artificial neural networks. For an input vector $\mathbf{x} = [x_1, x_2, \dots, x_n]^T \in \{0, 1\}^n$, fixed excitatory synaptic weights $\mathbf{w} = [w_1, w_2, \dots, w_n]^T$, and a firing threshold $\theta \in \mathbb{R}$:
1. **Weighted Input Sum**:
   $$z = \sum_{i=1}^n w_i \cdot x_i = \mathbf{w}^T \mathbf{x}$$
2. **Quantized Firing Rule**:
   $$y = \Theta(z - \theta) = \begin{cases} 1, & \text{if } z \ge \theta \\ 0, & \text{if } z < \theta \end{cases}$$

#### 2.2 Truth-Table Verification of Boolean Logic Gates
The implementation in `roadguard::fundamentals::McCullochPittsNeuron` implements canonical threshold logic gates:
- **AND Gate** ($\mathbf{w} = [1.0, 1.0]^T, \theta = 2.0$):
  - $(0, 0) \to z = 0.0 < 2.0 \implies 0$
  - $(0, 1) \to z = 1.0 < 2.0 \implies 0$
  - $(1, 0) \to z = 1.0 < 2.0 \implies 0$
  - $(1, 1) \to z = 2.0 \ge 2.0 \implies 1$
- **OR Gate** ($\mathbf{w} = [1.0, 1.0]^T, \theta = 1.0$):
  - $(0, 0) \to z = 0.0 < 1.0 \implies 0$
  - $(0, 1) \to z = 1.0 \ge 1.0 \implies 1$
  - $(1, 0) \to z = 1.0 \ge 1.0 \implies 1$
  - $(1, 1) \to z = 2.0 \ge 1.0 \implies 1$
- **NOT Gate** ($\mathbf{w} = [-1.0]^T, \theta = 0.0$):
  - $(0) \to z = 0.0 \ge 0.0 \implies 1$
  - $(1) \to z = -1.0 < 0.0 \implies 0$

---

### 3. Continuous Activation Functions (`NNF-008`)

#### 3.1 Logistic Sigmoid Formulation
To enable continuous gradient flow during backpropagation, the discrete step is replaced by the logistic sigmoid:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

*Numerical Stability Implementation*:
To prevent floating-point underflow or overflow for extreme inputs $|z| > 50$:
$$\sigma(z) = \begin{cases} \frac{1}{1 + e^{-z}}, & \text{if } z \ge 0 \\ \frac{e^z}{1 + e^z}, & \text{if } z < 0 \end{cases}$$

#### 3.2 Exact Analytical Derivative
The derivative of the logistic sigmoid with respect to pre-activation input $z$ is:
$$\sigma'(z) = \frac{d}{dz} \left(1 + e^{-z}\right)^{-1} = -\left(1 + e^{-z}\right)^{-2} (-e^{-z}) = \left(\frac{1}{1 + e^{-z}}\right) \left(\frac{e^{-z}}{1 + e^{-z}}\right) = \sigma(z) \left(1 - \sigma(z)\right)$$

When backpropagating through an activated layer where $a = \sigma(z)$ is already cached, the derivative evaluates with zero transcendental calls:
$$\sigma'(z) = a \cdot (1 - a)$$
*Property*: Maximum derivative occurs at $z = 0$, where $\sigma'(0) = 0.5 \cdot 0.5 = 0.25$.

---

### 4. Sigmoid Continuous Neuron
The `roadguard::fundamentals::SigmoidNeuron` model extends the threshold unit with continuous inputs and an explicit bias term $b \in \mathbb{R}$:
$$z = \mathbf{w}^T \mathbf{x} + b = \sum_{i=1}^n w_i \cdot x_i + b$$
$$a = \sigma(z) \in (0.0, 1.0)$$

---

### 5. Dense Layer Abstraction (`NNF-009`)

#### 5.1 Dimension Conventions
A fully-connected dense layer with $D_{\text{in}}$ inputs and $D_{\text{out}}$ outputs operates on batch tensors of shape $B \times D_{\text{in}}$:
- **Input Tensor**: $X \in \mathbb{R}^{B \times D_{\text{in}}}$
- **Weight Matrix**: $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$
- **Bias Row Vector**: $\mathbf{b} \in \mathbb{R}^{1 \times D_{\text{out}}}$
- **Linear Pre-activation**:
  $$Z = X W + \mathbf{b} \in \mathbb{R}^{B \times D_{\text{out}}}$$
  (where $\mathbf{b}$ broadcasts across all $B$ batch rows via trailing-axis broadcasting).
- **Post-activation Output**:
  $$A = \sigma(Z) \in \mathbb{R}^{B \times D_{\text{out}}}$$

#### 5.2 Intermediate State Caching
For exact reverse-mode backpropagation, each dense layer caches:
1. `cached_X_`: Ingested input tensor ($B \times D_{\text{in}}$).
2. `cached_Z_`: Linear pre-activation tensor ($B \times D_{\text{out}}$).
3. `cached_A_`: Activated output tensor ($B \times D_{\text{out}}$).

---

### 6. Loss Function (`NNF-011`)
The baseline optimization objective is **Mean Squared Error (MSE)** evaluated over batch size $B$ and output dimension $D_{\text{out}}$ ($N = B \cdot D_{\text{out}}$):
$$L(\hat{Y}, Y) = \frac{1}{N} \sum_{i=1}^B \sum_{j=1}^{D_{\text{out}}} (\hat{Y}_{i, j} - Y_{i, j})^2$$

The analytical gradient of the scalar loss with respect to network predictions $\hat{Y}$ is:
$$\frac{\partial L}{\partial \hat{Y}_{i, j}} = \frac{2}{N} (\hat{Y}_{i, j} - Y_{i, j}) \in \mathbb{R}^{B \times D_{\text{out}}}$$

---

### 7. Analytical Backpropagation Derivations (`NNF-010`)
Given upstream loss gradient $\frac{\partial L}{\partial A}$ from subsequent layers or loss computation, the layer applies the multivariate chain rule:

#### 7.1 Pre-activation Gradient
By element-wise chain rule:
$$\delta_{i, j} = \frac{\partial L}{\partial Z_{i, j}} = \frac{\partial L}{\partial A_{i, j}} \cdot \sigma'(Z_{i, j}) = \frac{\partial L}{\partial A_{i, j}} \odot \left(A_{i, j} \cdot (1 - A_{i, j})\right)$$
In tensor notation:
$$\frac{\partial L}{\partial Z} = \frac{\partial L}{\partial A} \odot \sigma'(Z) \in \mathbb{R}^{B \times D_{\text{out}}}$$

#### 7.2 Weight Gradient Matrix
Since $Z = X W + \mathbf{b}$, the total derivative with respect to weight element $W_{k, j}$ summed across the batch is:
$$\frac{\partial L}{\partial W_{k, j}} = \sum_{i=1}^B \frac{\partial L}{\partial Z_{i, j}} \cdot \frac{\partial Z_{i, j}}{\partial W_{k, j}} = \sum_{i=1}^B X_{i, k} \cdot \delta_{i, j} = \left[X^T \cdot \frac{\partial L}{\partial Z}\right]_{k, j}$$
In matrix notation:
$$\frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial Z} \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$$

#### 7.3 Bias Gradient Vector
Since bias $\mathbf{b}_j$ is added identically to each batch row:
$$\frac{\partial L}{\partial \mathbf{b}_j} = \sum_{i=1}^B \frac{\partial L}{\partial Z_{i, j}} \cdot \frac{\partial Z_{i, j}}{\partial \mathbf{b}_j} = \sum_{i=1}^B \delta_{i, j}$$
In tensor notation:
$$\frac{\partial L}{\partial \mathbf{b}} = \sum_{\text{batch rows}} \frac{\partial L}{\partial Z} \in \mathbb{R}^{1 \times D_{\text{out}}}$$

#### 7.4 Input Gradient (Backpropagation to Preceding Layer)
To propagate error backwards to layer $l-1$:
$$\frac{\partial L}{\partial X_{i, k}} = \sum_{j=1}^{D_{\text{out}}} \frac{\partial L}{\partial Z_{i, j}} \cdot \frac{\partial Z_{i, j}}{\partial X_{i, k}} = \sum_{j=1}^{D_{\text{out}}} \delta_{i, j} \cdot W_{k, j} = \left[\frac{\partial L}{\partial Z} \cdot W^T\right]_{i, k}$$
In matrix notation:
$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z} \cdot W^T \in \mathbb{R}^{B \times D_{\text{in}}}$$

---

### 8. Numerical Gradient Checking Verification
To guarantee that manual analytical backpropagation is 100% bug-free, every trainable parameter $\theta_k$ is verified against two-sided finite differences:
$$\left[\nabla_{\text{num}} L(\mathbf{\theta})\right]_k = \frac{L(\mathbf{\theta} + \epsilon \mathbf{e}_k) - L(\mathbf{\theta} - \epsilon \mathbf{e}_k)}{2\epsilon}$$
with $\epsilon = 10^{-6}$.

*Measured Result*:
On an unconstrained multi-layer network, analytical gradients match numerical gradients with a maximum relative error of **$3.291982 \times 10^{-10}$**, far below the strict threshold of $10^{-5}$.

---

### 9. Explicit Parameter vs Hyperparameter Tracking (`NNF-012`)

| Aspect | Trainable Parameters | Operational Hyperparameters |
| :--- | :--- | :--- |
| **Definition** | Internal numerical weights and biases updated during gradient descent. | Structural and optimization settings fixed prior to training execution. |
| **Examples** | Weight matrices ($W^{(1)}, W^{(2)}$), Bias vectors ($\mathbf{b}^{(1)}, \mathbf{b}^{(2)}$). | Learning rate ($\eta$), Layer dimensions ($[2, 4, 1]$), Activation type (`Sigmoid`), Batch size, Epochs, Random seed. |
| **C++ Container** | `roadguard::fundamentals::ParameterRegistry` | `roadguard::fundamentals::HyperparameterConfig` |
| **Export Format** | `outputs/phase5/parameters/parameter_registry.json` | `outputs/phase5/parameters/hyperparameters.json` |

---

### 10. XOR Nonlinear Classification Demonstration
The classic exclusive-OR (XOR) problem is linearly inseparable and cannot be solved by a single perceptron.
- **Architecture**: Sequential MLP $[2 \to 4 \to 1]$ (17 trainable parameters).
- **Optimization**: Gradient Descent with learning rate $\eta = 1.0$.
- **Predeclared Acceptance Criteria**:
  1. Loss reduction $> 90\%$ over training trajectory.
  2. Final MSE $< 0.02$.
  3. Binary accuracy: 100% on all 4 combinations ($[0,0]\to 0, [0,1]\to 1, [1,0]\to 1, [1,1]\to 0$) under threshold $0.5$.
- **Measured Empirical Result**:
  - Initial Loss: $0.260076$
  - Final Loss: **$0.0005688$** (**$99.78\%$** loss reduction)
  - Predictions: $[0.0138, 0.9744, 0.9769, 0.0299]$ $\longrightarrow$ **100% Correct**.
