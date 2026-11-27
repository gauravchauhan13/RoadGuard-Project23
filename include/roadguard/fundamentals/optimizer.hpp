#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include "roadguard/fundamentals/dense_layer.hpp"
#include "roadguard/fundamentals/mlp.hpp"
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>

namespace roadguard::fundamentals {

/**
 * @brief Abstract base class for parameter optimization algorithms.
 * 
 * Provides an architecture-consistent interface for updating model parameters
 * (weights and biases) given accumulated analytical gradients.
 */
class Optimizer {
public:
    virtual ~Optimizer() = default;

    /// Update parameters of all layers in a MultilayerPerceptron
    virtual void step(MultilayerPerceptron& mlp) = 0;

    /// Update a single parameter tensor given its analytical gradient and state index
    virtual void step_param(Tensor& param, const Tensor& grad, size_t param_idx) = 0;

    /// Reset internal state (e.g. velocities, accumulators)
    virtual void reset() {}

    /// Canonical optimizer name
    [[nodiscard]] virtual std::string name() const = 0;

    /// Current learning rate
    [[nodiscard]] double learning_rate() const noexcept { return lr_; }

    /// Set learning rate (validates lr > 0)
    virtual void set_learning_rate(double lr) {
        if (lr <= 0.0) {
            throw std::invalid_argument("Optimizer: learning rate must be strictly positive (got " + std::to_string(lr) + ").");
        }
        lr_ = lr;
    }

protected:
    explicit Optimizer(double lr) : lr_(lr) {
        if (lr <= 0.0) {
            throw std::invalid_argument("Optimizer: learning rate must be strictly positive (got " + std::to_string(lr) + ").");
        }
    }

    double lr_{0.01};
};

/**
 * @brief Batch Gradient Descent Optimizer.
 * 
 * Updates model parameters using the average gradient computed over the entire training set:
 *   theta_{t+1} = theta_t - eta * grad_t
 */
class BatchGD : public Optimizer {
public:
    explicit BatchGD(double learning_rate = 0.01);

    void step(MultilayerPerceptron& mlp) override;
    void step_param(Tensor& param, const Tensor& grad, size_t param_idx) override;
    [[nodiscard]] std::string name() const override { return "BatchGD"; }
};

/**
 * @brief Stochastic Gradient Descent Optimizer (true single-sample SGD).
 * 
 * Updates parameters immediately for each training sample:
 *   theta_{t+1} = theta_t - eta * grad_i
 */
class SGD : public Optimizer {
public:
    explicit SGD(double learning_rate = 0.01);

    void step(MultilayerPerceptron& mlp) override;
    void step_param(Tensor& param, const Tensor& grad, size_t param_idx) override;
    [[nodiscard]] std::string name() const override { return "SGD"; }
};

/**
 * @brief Classical Momentum Optimizer (Polyak Momentum).
 * 
 * Accumulates past gradients in an exponential moving average velocity vector:
 *   v_t = mu * v_{t-1} + grad_t
 *   theta_{t+1} = theta_t - eta * v_t
 */
class MomentumOptimizer : public Optimizer {
public:
    explicit MomentumOptimizer(double learning_rate = 0.01, double momentum = 0.9);

    void step(MultilayerPerceptron& mlp) override;
    void step_param(Tensor& param, const Tensor& grad, size_t param_idx) override;
    void reset() override;

    [[nodiscard]] std::string name() const override { return "Momentum"; }
    [[nodiscard]] double momentum() const noexcept { return momentum_; }
    void set_momentum(double mu);

    [[nodiscard]] const std::vector<Tensor>& velocities() const noexcept { return velocities_; }

private:
    double momentum_{0.9};
    std::vector<Tensor> velocities_;
};

/**
 * @brief Nesterov Accelerated Gradient (NAG) Optimizer.
 * 
 * Evaluates updates with an anticipatory look-ahead gradient correction:
 *   v_t = mu * v_{t-1} + grad_t
 *   theta_{t+1} = theta_t - eta * (grad_t + mu * v_t)
 * 
 * When mu = 0, reduces to standard gradient descent.
 * Differs from classical Momentum by adding an anticipatory step -eta * mu * v_t.
 */
class NesterovOptimizer : public Optimizer {
public:
    explicit NesterovOptimizer(double learning_rate = 0.01, double momentum = 0.9);

    void step(MultilayerPerceptron& mlp) override;
    void step_param(Tensor& param, const Tensor& grad, size_t param_idx) override;
    void reset() override;

    [[nodiscard]] std::string name() const override { return "Nesterov"; }
    [[nodiscard]] double momentum() const noexcept { return momentum_; }
    void set_momentum(double mu);

    [[nodiscard]] const std::vector<Tensor>& velocities() const noexcept { return velocities_; }

private:
    double momentum_{0.9};
    std::vector<Tensor> velocities_;
};

} // namespace roadguard::fundamentals
