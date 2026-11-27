#pragma once

#include <vector>
#include <string>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <cmath>

namespace roadguard::fundamentals {

/**
 * @brief Dynamic multi-dimensional Tensor abstraction with row-major contiguous storage.
 * 
 * Supports arbitrary ranks, trailing-axis broadcasting, element-wise arithmetic,
 * inner products, reshaping, and formatted visualization outputs.
 */
class Tensor {
public:
    // --- Constructors ---
    Tensor();
    explicit Tensor(const std::vector<size_t>& shape, double init_val = 0.0);
    Tensor(const std::vector<size_t>& shape, const std::vector<double>& data);
    Tensor(std::initializer_list<size_t> shape, std::initializer_list<double> data);

    // --- Static Factory Methods ---
    static Tensor scalar(double value);
    static Tensor zeros(const std::vector<size_t>& shape);
    static Tensor ones(const std::vector<size_t>& shape);
    static Tensor arange(double start, double stop, double step = 1.0);
    static Tensor from_2d(const std::vector<std::vector<double>>& matrix);

    // --- Shape & Dimension Inspection ---
    [[nodiscard]] size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] const std::vector<size_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] const std::vector<size_t>& strides() const noexcept { return strides_; }
    [[nodiscard]] size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }

    // --- Raw Data Access ---
    [[nodiscard]] const std::vector<double>& data() const noexcept { return data_; }
    [[nodiscard]] std::vector<double>& mutable_data() noexcept { return data_; }
    [[nodiscard]] const double* data_ptr() const noexcept { return data_.data(); }
    [[nodiscard]] double* data_ptr() noexcept { return data_.data(); }

    // --- Indexing & Element Access ---
    [[nodiscard]] double operator[](size_t linear_index) const { return data_[linear_index]; }
    [[nodiscard]] double& operator[](size_t linear_index) { return data_[linear_index]; }
    [[nodiscard]] double at(size_t linear_index) const;
    [[nodiscard]] double& at(size_t linear_index);

    [[nodiscard]] double operator()(const std::vector<size_t>& indices) const;
    [[nodiscard]] double& operator()(const std::vector<size_t>& indices);
    [[nodiscard]] double at(const std::vector<size_t>& indices) const;
    [[nodiscard]] double& at(const std::vector<size_t>& indices);

    // Rank-2 Convenience Indexing
    [[nodiscard]] double operator()(size_t row, size_t col) const;
    [[nodiscard]] double& operator()(size_t row, size_t col);

    // --- Reshaping & Structural Operations ---
    [[nodiscard]] Tensor reshape(const std::vector<size_t>& new_shape) const;
    [[nodiscard]] Tensor flatten() const;
    [[nodiscard]] Tensor transpose_2d() const;

    // --- Broadcasting ---
    [[nodiscard]] static bool can_broadcast(
        const std::vector<size_t>& shape_a,
        const std::vector<size_t>& shape_b,
        std::vector<size_t>& broadcasted_shape
    );
    [[nodiscard]] Tensor broadcast_to(const std::vector<size_t>& target_shape) const;

    // --- Element-wise Tensor Arithmetic ---
    [[nodiscard]] Tensor operator+(const Tensor& other) const;
    [[nodiscard]] Tensor operator-(const Tensor& other) const;
    [[nodiscard]] Tensor operator*(const Tensor& other) const;
    [[nodiscard]] Tensor operator/(const Tensor& other) const;

    Tensor& operator+=(const Tensor& other);
    Tensor& operator-=(const Tensor& other);
    Tensor& operator*=(const Tensor& other);
    Tensor& operator/=(const Tensor& other);

    // --- Scalar Arithmetic ---
    [[nodiscard]] Tensor operator+(double scalar) const;
    [[nodiscard]] Tensor operator-(double scalar) const;
    [[nodiscard]] Tensor operator*(double scalar) const;
    [[nodiscard]] Tensor operator/(double scalar) const;

    friend Tensor operator+(double scalar, const Tensor& tensor);
    friend Tensor operator-(double scalar, const Tensor& tensor);
    friend Tensor operator*(double scalar, const Tensor& tensor);
    friend Tensor operator/(double scalar, const Tensor& tensor);

    // --- Inner Products & Contractions ---
    [[nodiscard]] static double dot(const Tensor& a, const Tensor& b);
    [[nodiscard]] static Tensor matmul(const Tensor& a, const Tensor& b);

    // --- Statistical & Linear Algebra Reductions ---
    [[nodiscard]] double sum() const;
    [[nodiscard]] double mean() const;
    [[nodiscard]] double norm_frobenius() const;
    [[nodiscard]] double max() const;
    [[nodiscard]] double min() const;

    // --- Approximate Equality Testing ---
    [[nodiscard]] bool is_approx(const Tensor& other, double atol = 1e-7, double rtol = 1e-5) const;

    // --- Formatting and Serialization ---
    [[nodiscard]] std::string to_string(bool summary = false) const;
    void to_csv(const std::string& filepath) const;
    static Tensor from_csv(const std::string& filepath);

    friend std::ostream& operator<<(std::ostream& os, const Tensor& tensor);

private:
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    std::vector<double> data_;

    void compute_strides();
    [[nodiscard]] size_t get_linear_offset(const std::vector<size_t>& indices) const;
};

} // namespace roadguard::fundamentals
