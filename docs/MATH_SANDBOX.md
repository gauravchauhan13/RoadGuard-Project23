# RoadGuard Mathematical and Tensor Sandbox Specification
## Project 23 — Urban Pothole and Road Damage Assessment System
### Module 4: Neural Network Fundamentals Sandbox

---

### 1. Purpose and Requirement Traceability
This document provides the theoretical foundation, architecture, mathematical specifications, and empirical validation rules for the **C++20 Mathematical and Tensor Sandbox** in **Project 23 (Urban Pothole and Road Damage Assessment System)**.

This sandbox directly satisfies:
- **`problem.txt` Requirement #3**:
  > *"Build a C, C++ or Java mathematical sandbox for tensors, broadcasting, inner products, reshaping, SVD and numerical gradient checking, with visual outputs that explain the computations."*
- **`docs/SRS.md` Requirements**:
  - **NNF-001**: Tensor Data Structure
  - **NNF-002**: Tensor Broadcasting
  - **NNF-003**: Inner Products & Contractions
  - **NNF-004**: Tensor Reshaping & Slicing
  - **NNF-005**: Singular Value Decomposition
  - **NNF-006**: Numerical Gradient Checking

---

### 2. Multi-Dimensional Tensor Abstraction (`roadguard::fundamentals::Tensor`)

#### 2.1 Storage Order and Memory Layout
The `Tensor` abstraction encapsulates arbitrary multi-dimensional numeric data in a contiguous, row-major `std::vector<double>` buffer.

For a tensor of rank $D$ with shape tuple $\mathbf{d} = (d_0, d_1, \dots, d_{D-1})$, the strides tuple $\mathbf{s} = (s_0, s_1, \dots, s_{D-1})$ is computed recursively from the trailing dimension:
$$s_{D-1} = 1$$
$$s_i = s_{i+1} \cdot d_{i+1}, \quad \text{for } i = D-2, D-3, \dots, 0$$

Given a multi-dimensional index tuple $\mathbf{i} = (i_0, i_1, \dots, i_{D-1})$, the 1D linear buffer offset is:
$$\text{offset}(\mathbf{i}) = \sum_{k=0}^{D-1} i_k \cdot s_k$$

#### 2.2 Invariant Guarantees & Bounds Checking
1. **Contiguity Guarantee**: All elements reside in a single contiguous memory block accessible via `data_ptr()`.
2. **Bounds Checking**:
   - Operator `[]` provides zero-overhead unchecked linear access for inner compute loops.
   - Method `at(linear_index)` and multi-index `at(indices)` validate bounds against dimension boundaries, throwing `std::out_of_range` on violation.
   - Shape mismatch or invalid dimensions throw `std::invalid_argument`.

---

### 3. Trailing-Axis Tensor Broadcasting (`NNF-002`)

#### 3.1 Compatibility Rules
Broadcasting follows the standard multi-dimensional alignment convention (NumPy/PyTorch trailing-axis alignment). Given two tensors $A$ and $B$ of ranks $R_A$ and $R_B$:
1. Align the shape tuples starting from the rightmost (trailing) axes.
2. For any dimension position $k$ from the right:
   - If one tensor lacks that dimension, prepend a virtual dimension of size $1$.
   - Dimensions are compatible if $d_A = d_B$, or if either $d_A = 1$ or $d_B = 1$.
   - If neither condition holds, broadcasting fails and throws `std::invalid_argument`.
3. The resulting broadcasted shape dimension is:
   $$d_{\text{out}} = \max(d_A, d_B)$$

#### 3.2 Coordinate Mapping
During broadcast expansion, an index coordinate $i_{\text{out}, k}$ in the output maps to the operand coordinate:
$$i_{\text{operand}, k} = \begin{cases} 0, & \text{if } d_{\text{operand}, k} = 1 \\ i_{\text{out}, k}, & \text{otherwise} \end{cases}$$

---

### 4. Inner Products and Contractions (`NNF-003`)

#### 4.1 Vector Dot Product
For two 1D tensors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^N$:
$$\langle \mathbf{u}, \mathbf{v} \rangle = \mathbf{u} \cdot \mathbf{v} = \sum_{i=0}^{N-1} u_i \cdot v_i$$
Throws `std::invalid_argument` if either operand has rank $\ne 1$ or if lengths differ.

#### 4.2 Matrix-Matrix Multiplication (GEMM)
For matrices $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$, the contraction produces $C = A B \in \mathbb{R}^{M \times N}$:
$$C_{i, j} = \sum_{k=0}^{K-1} A_{i, k} \cdot B_{k, j}$$
Throws `std::invalid_argument` if $A.\text{cols} \ne B.\text{rows}$.

#### 4.3 Matrix-Vector Multiplication
For matrix $A \in \mathbb{R}^{M \times K}$ and vector $\mathbf{x} \in \mathbb{R}^K$:
$$y_i = \sum_{k=0}^{K-1} A_{i, k} \cdot x_k, \quad \mathbf{y} \in \mathbb{R}^M$$

---

### 5. Reshaping and Flattening (`NNF-004`)
- **Reshape**: Reinterprets the underlying linear buffer under a new shape tuple $\mathbf{d}_{\text{new}}$.
  - *Constraint*: Total element count must be conserved:
    $$\prod_{k=0}^{D_{\text{new}}-1} d_{\text{new}, k} = \prod_{k=0}^{D_{\text{orig}}-1} d_{\text{orig}, k} = N$$
  - Throws `std::invalid_argument` if element counts do not match.
- **Flatten**: Reshapes any multi-dimensional tensor into a 1D vector of length $N$.
- **Zero-Copy Philosophy**: Because elements remain in row-major order, reshaping involves zero memory reallocation or data copying.

---

### 6. Singular Value Decomposition (`NNF-005`)

#### 6.1 Mathematical Formulation
Every real matrix $A \in \mathbb{R}^{M \times N}$ can be factored into:
$$A = U \Sigma V^T$$
where:
- $U \in \mathbb{R}^{M \times K}$ has orthonormal columns ($U^T U = I_K$).
- $\Sigma = \text{diag}(\sigma_1, \sigma_2, \dots, \sigma_K) \in \mathbb{R}^{K \times K}$ contains real, non-negative singular values sorted in descending order: $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_K \ge 0$.
- $V \in \mathbb{R}^{N \times K}$ has orthonormal columns ($V^T V = I_K$), with $V^T \in \mathbb{R}^{K \times N}$.
- $K = \min(M, N)$.

#### 6.2 Educational One-Sided Jacobi Algorithm
Project 23 implements an exact, self-contained One-Sided Jacobi SVD algorithm (Demmel & Veselić, 1992):
1. **Column Orthogonalization**: We seek an orthogonal matrix $V$ such that $B = A V$ has mutually orthogonal columns.
2. In each sweep, for all column pairs $(p, q)$ ($0 \le p < q < N$):
   $$\alpha = \|B_{:, p}\|^2, \quad \beta = \|B_{:, q}\|^2, \quad \gamma = B_{:, p} \cdot B_{:, q}$$
   The Jacobi rotation angle parameter is:
   $$\zeta = \frac{\beta - \alpha}{2\gamma}, \quad t = \frac{\text{sgn}(\zeta)}{|\zeta| + \sqrt{1 + \zeta^2}}, \quad c = \frac{1}{\sqrt{1 + t^2}}, \quad s = t \cdot c$$
   The columns of $B$ and $V$ are rotated simultaneously in plane $(p, q)$.
3. Sweeps continue until $\max_{p < q} \frac{|\gamma|}{\sqrt{\alpha \beta}} < 10^{-12}$.
4. Upon convergence, singular values are $\sigma_j = \|B_{:, j}\|_2$, and left singular vectors are $\mathbf{u}_j = B_{:, j} / \sigma_j$.
5. Columns are permuted so $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_K$.
6. For wide matrices ($M < N$), the decomposition is executed on $A^T$ and transposed.

#### 6.3 Low-Rank Approximation and Reconstruction
The rank-$r$ truncated approximation ($r \le K$) is:
$$A_r = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^T$$
The cumulative energy ratio captured by the top $r$ components is:
$$E_r = \frac{\sum_{i=1}^r \sigma_i^2}{\sum_{i=1}^K \sigma_i^2} \in [0.0, 1.0]$$

---

### 7. Numerical Gradient Checking (`NNF-006`)

#### 7.1 Two-Sided Central Difference
To verify analytical gradients during future backpropagation implementation, finite-difference numerical differentiation is performed with a step size $\epsilon = 10^{-6}$:
$$\left[\nabla_{\text{num}} f(\mathbf{\theta})\right]_i = \frac{f(\mathbf{\theta} + \epsilon \mathbf{e}_i) - f(\mathbf{\theta} - \epsilon \mathbf{e}_i)}{2\epsilon} = \frac{\partial f}{\partial \theta_i} + \mathcal{O}(\epsilon^2)$$

#### 7.2 Numerical Error Metrics
The numerical gradient $\mathbf{g}_{\text{num}}$ is compared against the analytical gradient $\mathbf{g}_{\text{ana}}$ using two complementary error metrics:
1. **Maximum Absolute Coordinate Error**:
   $$E_{\text{abs}} = \|\mathbf{g}_{\text{num}} - \mathbf{g}_{\text{ana}}\|_{\infty} = \max_i |g_{\text{num}, i} - g_{\text{ana}, i}|$$
2. **Normalized Relative Norm Error**:
   $$E_{\text{rel}} = \frac{\|\mathbf{g}_{\text{num}} - \mathbf{g}_{\text{ana}}\|_2}{\max\left(\|\mathbf{g}_{\text{num}}\|_2 + \|\mathbf{g}_{\text{ana}}\|_2, 10^{-12}\right)}$$

*Acceptance Threshold*: The check passes if $E_{\text{rel}} \le 10^{-5}$ or $E_{\text{abs}} \le 10^{-5}$.

---

### 8. Numerical Policy and Tolerances

| Operation | Metric | Tolerance | Rationale |
| :--- | :--- | :---: | :--- |
| **Tensor Approximate Equality** | $|a_i - b_i| \le \text{atol} + \text{rtol} \cdot |b_i|$ | $\text{atol}=10^{-7}, \text{rtol}=10^{-5}$ | Accommodates IEEE-754 double precision accumulation. |
| **SVD Reconstruction** | $\|A - U \Sigma V^T\|_F$ | $< 10^{-10}$ | High precision guaranteed by Jacobi sweeps. |
| **SVD Orthogonality** | $\|U^T U - I\|_F, \|V^T V - I\|_F$ | $< 10^{-10}$ | Preserves isometry of orthogonal bases. |
| **Gradient Checking** | $E_{\text{rel}}$ | $\le 10^{-5}$ | Central difference truncates at $\mathcal{O}(\epsilon^2) \approx 10^{-12}$, floating-point roundoff at $\approx 10^{-10}$. |

---

### 9. Demonstration Executable and Visual Output Architecture
The executable `roadguard_math_demo` generates all required evidence files under `outputs/phase4/`:
- `tensor/tensor_demo.txt`: Element inspection and stride logs.
- `broadcasting/broadcast_demo.csv` & `broadcast_matrix_plus_row.svg`: Visual broadcasting diagram.
- `inner_product/inner_product_demo.csv` & `matrix_multiplication.svg`: Visual matrix multiplication diagram.
- `reshape/reshape_demo.txt` & `reshape_visualization.svg`: Visual 1D-to-2D memory mapping diagram.
- `svd/svd_input.csv`, `svd_singular_values.csv`, `svd_reconstruction.csv`, `svd_metrics.json`, & `svd_spectrum_and_lowrank.svg`: Visual SVD spectrum and low-rank approximation plot.
- `gradient_check/gradient_check.csv`, `gradient_metrics.json`, & `gradient_comparison.svg`: Visual gradient comparison plot.
- `summary/phase4_summary.json`: Verification summary manifest.
