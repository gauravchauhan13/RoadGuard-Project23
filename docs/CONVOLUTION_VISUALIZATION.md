# Project 23 — Convolution Mathematics and Visualization

## 1. Executive Summary

This document explains the mathematical foundations, discrete sliding-window mechanics, and visual explanation models implemented for **2D and 3D Convolution Operations** under **Project 23 Requirement #7**:

> *"visualize representative 2D and, where appropriate, 3D convolution operations"*

The implementation resides natively in C++20 (`include/roadguard/fundamentals/convolution.hpp`, `src/fundamentals/convolution.cpp`, `src/fundamentals/phase8_visualization.cpp`) and exports machine-readable traces, standalone SVG diagrams, and companion Python visualization plots.

---

## 2. 2D Convolution Formulation and Sliding Window Trace

### 2.1 Continuous and Discrete Definitions

In spatial image processing and neural feature extraction, the 2D cross-correlation (commonly referred to as convolution in deep learning) of a single-channel input $X \in \mathbb{R}^{H_{in} \times W_{in}}$ with a kernel $K \in \mathbb{R}^{K_H \times K_W}$ and bias $b \in \mathbb{R}$ is defined as:

$$Y(i, j) = b + \sum_{m=0}^{K_H-1} \sum_{n=0}^{K_W-1} X(i \cdot S_H + m - P_H, \; j \cdot S_W + n - P_W) \cdot K(m, n)$$

where:
- $S_H, S_W$ are the vertical and horizontal strides.
- $P_H, P_W$ are the vertical and horizontal zero-padding values.
- $Y \in \mathbb{R}^{H_{out} \times W_{out}}$ is the resulting output feature map.

The output spatial dimensions are governed strictly by the floor function:
$$H_{out} = \left\lfloor \frac{H_{in} + 2P_H - K_H}{S_H} \right\rfloor + 1, \qquad W_{out} = \left\lfloor \frac{W_{in} + 2P_W - K_W}{S_W} \right\rfloor + 1$$

### 2.2 Representative Numerical Walkthrough

Consider a representative input patch $X \in \mathbb{R}^{3 \times 3}$ and edge-detection kernel $K \in \mathbb{R}^{2 \times 2}$ with stride $S=1$ and padding $P=0$:

$$X = \begin{bmatrix} 1.0 & 2.0 & 3.0 \\ 0.0 & 1.0 & 4.0 \\ 5.0 & 6.0 & 0.0 \end{bmatrix}, \qquad K = \begin{bmatrix} 1.0 & 0.0 \\ -1.0 & 2.0 \end{bmatrix}, \qquad b = 0.5$$

Output spatial shape: $H_{out} = \lfloor (3 - 2)/1 \rfloor + 1 = 2$, $W_{out} = \lfloor (3 - 2)/1 \rfloor + 1 = 2$.

#### Multiply-Accumulate (MAC) Breakdown per Output Cell:

1. **Cell $(0, 0)$** — Input receptive field $X[0:2, 0:2] = \begin{bmatrix} 1.0 & 2.0 \\ 0.0 & 1.0 \end{bmatrix}$:
   $$\text{MAC} = (1.0 \times 1.0) + (2.0 \times 0.0) + (0.0 \times -1.0) + (1.0 \times 2.0) = 1.0 + 0.0 + 0.0 + 2.0 = 3.0$$
   $$Y(0, 0) = 3.0 + 0.5 = \mathbf{3.5}$$

2. **Cell $(0, 1)$** — Input receptive field $X[0:2, 1:3] = \begin{bmatrix} 2.0 & 3.0 \\ 1.0 & 4.0 \end{bmatrix}$:
   $$\text{MAC} = (2.0 \times 1.0) + (3.0 \times 0.0) + (1.0 \times -1.0) + (4.0 \times 2.0) = 2.0 + 0.0 - 1.0 + 8.0 = 9.0$$
   $$Y(0, 1) = 9.0 + 0.5 = \mathbf{9.5}$$

3. **Cell $(1, 0)$** — Input receptive field $X[1:3, 0:2] = \begin{bmatrix} 0.0 & 1.0 \\ 5.0 & 6.0 \end{bmatrix}$:
   $$\text{MAC} = (0.0 \times 1.0) + (1.0 \times 0.0) + (5.0 \times -1.0) + (6.0 \times 2.0) = 0.0 + 0.0 - 5.0 + 12.0 = 7.0$$
   $$Y(1, 0) = 7.0 + 0.5 = \mathbf{7.5}$$

4. **Cell $(1, 1)$** — Input receptive field $X[1:3, 1:3] = \begin{bmatrix} 1.0 & 4.0 \\ 6.0 & 0.0 \end{bmatrix}$:
   $$\text{MAC} = (1.0 \times 1.0) + (4.0 \times 0.0) + (6.0 \times -1.0) + (0.0 \times 2.0) = 1.0 + 0.0 - 6.0 + 0.0 = -5.0$$
   $$Y(1, 1) = -5.0 + 0.5 = \mathbf{-4.5}$$

Resulting feature map:
$$Y = \begin{bmatrix} 3.5 & 9.5 \\ 7.5 & -4.5 \end{bmatrix}$$

This exact sequence is logged dynamically during execution in `outputs/phase8/convolution/conv2d_mac_trace.csv`.

---

## 3. 3D Convolution Formulation and Spatio-Temporal Mechanics

### 3.1 Mathematical Definition

When processing volumetric spatial data (such as depth scans or ground-penetrating radar) or temporal sequences (such as video frames captured by a moving municipal inspection vehicle), 2D convolution fails to capture cross-frame correlations. A true 3D convolution slides a volumetric kernel across depth/time ($D$), height ($H$), and width ($W$):

$$Y(d, i, j) = b + \sum_{p=0}^{K_D-1} \sum_{m=0}^{K_H-1} \sum_{n=0}^{K_W-1} X(d \cdot S_D + p, \; i \cdot S_H + m, \; j \cdot S_W + n) \cdot K(p, m, n)$$

where the output volume dimensions are:
$$D_{out} = \left\lfloor \frac{D_{in} + 2P_D - K_D}{S_D} \right\rfloor + 1, \quad H_{out} = \left\lfloor \frac{H_{in} + 2P_H - K_H}{S_H} \right\rfloor + 1, \quad W_{out} = \left\lfloor \frac{W_{in} + 2P_W - K_W}{S_W} \right\rfloor + 1$$

### 3.2 Crucial Distinction: Multi-Channel 2D Conv vs. True 3D Conv

In deep learning literature and engineering implementations, there is frequent confusion between multi-channel 2D convolution and 3D convolution:

| Property | Multi-Channel 2D Convolution (e.g. RGB Image) | True 3D Convolution (e.g. Spatio-Temporal Video) |
| :--- | :--- | :--- |
| **Input Shape** | $[C_{in}, H, W]$ (Channels are features, not spatial coordinates) | $[D, H, W]$ or $[C_{in}, D, H, W]$ (Depth/Time is a spatial/temporal dimension) |
| **Kernel Shape** | $[C_{in}, K_H, K_W]$ | $[K_D, K_H, K_W]$ or $[C_{in}, K_D, K_H, K_W]$ |
| **Kernel Sliding Motion** | Slides in **2 directions** only (Height and Width) | Slides in **3 directions** (Depth/Time, Height, and Width) |
| **Channel Dimension Treatment** | Dot product collapses all $C_{in}$ channels into a **single scalar** | Kernel slides across temporal frames; preserves depth dimension $D_{out}$ |
| **Output Shape** | $[1, H_{out}, W_{out}]$ (or $[C_{out}, H_{out}, W_{out}]$) | $[D_{out}, H_{out}, W_{out}]$ (Preserves 3D volumetric structure) |
| **Pavement Engineering Application** | Static RGB pavement photograph analysis | Video sequence motion tracking, camera pitch vibration compensation, crack temporal persistence |

---

## 4. Visual Artifacts Generated in Phase 8

The C++ executable `roadguard_vision_demo` and Python visualizer generate the following artifacts in `outputs/phase8/convolution/`:

1. `2d_convolution.svg`: Scalable vector diagram illustrating input grid $X$, kernel overlay $K$, sliding window coordinates, and resulting feature map $Y$.
2. `3d_convolution.svg`: Isometric 3D wireframe rendering illustrating the volumetric kernel sliding through consecutive temporal slices.
3. `conv2d_mac_trace.csv`: Full tabular log of all 16 multiply-accumulate operations across the receptive fields.
4. `conv2d_summary.json`: JSON summary capturing input/output shapes, parameter counts, and validation checks.
5. `conv3d_summary.json`: JSON summary capturing volumetric sliding dimensions and verification checks.
6. `2d_convolution_map.png`: Heatmap visualization of the resulting 2D feature map.
