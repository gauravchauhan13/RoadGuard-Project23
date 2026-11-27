#pragma once

#include "roadguard/fundamentals/tensor.hpp"

namespace roadguard::fundamentals {

/**
 * @brief Canonical activation primitives and their exact analytical derivatives.
 * 
 * Supports Heaviside Step, Logistic Sigmoid, Hyperbolic Tangent (Tanh),
 * and their vector/tensor applications.
 */
class Activation {
public:
    // --- Scalar Operations ---
    
    /// Heaviside Step Activation: 1.0 if z >= 0.0, else 0.0
    [[nodiscard]] static double step(double z) noexcept;

    /// Step derivative educational convention: 0.0 almost everywhere.
    /// In classical analysis, the Heaviside step is non-differentiable at z=0 (distributional Dirac delta).
    /// Standard gradient-based backpropagation cannot learn through step activations due to zero gradients everywhere.
    [[nodiscard]] static double step_derivative(double z) noexcept;

    /// Logistic Sigmoid: sigma(z) = 1 / (1 + exp(-z))
    /// Numerically stable across the full double precision range
    [[nodiscard]] static double sigmoid(double z) noexcept;

    /// Sigmoid derivative with respect to pre-activation input z: sigma'(z) = sigma(z) * (1 - sigma(z))
    [[nodiscard]] static double sigmoid_derivative(double z) noexcept;

    /// Sigmoid derivative given already-activated output a = sigma(z): sigma'(z) = a * (1 - a)
    [[nodiscard]] static double sigmoid_derivative_from_output(double a) noexcept;

    /// Hyperbolic Tangent: tanh(z) = (exp(z) - exp(-z)) / (exp(z) + exp(-z))
    /// Zero-centered output in range (-1.0, 1.0); numerically stable across all finite inputs
    [[nodiscard]] static double tanh(double z) noexcept;

    /// Tanh derivative with respect to pre-activation input z: tanh'(z) = 1 - tanh(z)^2
    [[nodiscard]] static double tanh_derivative(double z) noexcept;

    /// Tanh derivative given already-activated output a = tanh(z): tanh'(z) = 1 - a^2
    [[nodiscard]] static double tanh_derivative_from_output(double a) noexcept;

    // --- Tensor Operations ---

    /// Apply step activation element-wise
    [[nodiscard]] static Tensor apply_step(const Tensor& z);

    /// Apply step derivative convention element-wise (returns tensor of zeros)
    [[nodiscard]] static Tensor apply_step_derivative(const Tensor& z);

    /// Apply sigmoid activation element-wise
    [[nodiscard]] static Tensor apply_sigmoid(const Tensor& z);

    /// Apply sigmoid derivative element-wise given pre-activation tensor z
    [[nodiscard]] static Tensor apply_sigmoid_derivative(const Tensor& z);

    /// Apply sigmoid derivative element-wise given post-activation tensor a
    [[nodiscard]] static Tensor apply_sigmoid_derivative_from_output(const Tensor& a);

    /// Apply tanh activation element-wise
    [[nodiscard]] static Tensor apply_tanh(const Tensor& z);

    /// Apply tanh derivative element-wise given pre-activation tensor z
    [[nodiscard]] static Tensor apply_tanh_derivative(const Tensor& z);

    /// Apply tanh derivative element-wise given post-activation tensor a
    [[nodiscard]] static Tensor apply_tanh_derivative_from_output(const Tensor& a);
};

} // namespace roadguard::fundamentals
