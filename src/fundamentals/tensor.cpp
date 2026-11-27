#include "roadguard/fundamentals/tensor.hpp"
#include <sstream>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <algorithm>

namespace roadguard::fundamentals {

Tensor::Tensor() : shape_{}, strides_{}, data_{} {}

Tensor::Tensor(const std::vector<size_t>& shape, double init_val)
    : shape_(shape) {
    size_t total_elements = 1;
    if (shape_.empty()) {
        total_elements = 1; // rank-0 scalar
    } else {
        for (size_t dim : shape_) {
            if (dim == 0) {
                total_elements = 0;
                break;
            }
            total_elements *= dim;
        }
    }
    data_.assign(total_elements, init_val);
    compute_strides();
}

Tensor::Tensor(const std::vector<size_t>& shape, const std::vector<double>& data)
    : shape_(shape), data_(data) {
    size_t expected_elements = 1;
    if (shape_.empty()) {
        expected_elements = 1;
    } else {
        for (size_t dim : shape_) {
            expected_elements *= dim;
        }
    }
    if (data_.size() != expected_elements) {
        throw std::invalid_argument("Tensor: data size does not match shape element count.");
    }
    compute_strides();
}

Tensor::Tensor(std::initializer_list<size_t> shape, std::initializer_list<double> data)
    : shape_(shape), data_(data) {
    size_t expected_elements = 1;
    if (shape_.empty()) {
        expected_elements = 1;
    } else {
        for (size_t dim : shape_) {
            expected_elements *= dim;
        }
    }
    if (data_.size() != expected_elements) {
        throw std::invalid_argument("Tensor: data size does not match shape element count.");
    }
    compute_strides();
}

Tensor Tensor::scalar(double value) {
    return Tensor({}, {value});
}

Tensor Tensor::zeros(const std::vector<size_t>& shape) {
    return Tensor(shape, 0.0);
}

Tensor Tensor::ones(const std::vector<size_t>& shape) {
    return Tensor(shape, 1.0);
}

Tensor Tensor::arange(double start, double stop, double step) {
    if (step == 0.0) {
        throw std::invalid_argument("Tensor::arange: step cannot be zero.");
    }
    std::vector<double> vals;
    if (step > 0.0) {
        for (double v = start; v < stop; v += step) {
            vals.push_back(v);
        }
    } else {
        for (double v = start; v > stop; v += step) {
            vals.push_back(v);
        }
    }
    return Tensor({vals.size()}, vals);
}

Tensor Tensor::from_2d(const std::vector<std::vector<double>>& matrix) {
    if (matrix.empty()) {
        return Tensor({0, 0}, {});
    }
    size_t rows = matrix.size();
    size_t cols = matrix[0].size();
    std::vector<double> flat;
    flat.reserve(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        if (matrix[r].size() != cols) {
            throw std::invalid_argument("Tensor::from_2d: ragged matrix rows are invalid.");
        }
        for (size_t c = 0; c < cols; ++c) {
            flat.push_back(matrix[r][c]);
        }
    }
    return Tensor({rows, cols}, flat);
}

void Tensor::compute_strides() {
    strides_.resize(shape_.size());
    if (shape_.empty()) {
        return;
    }
    size_t current_stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[static_cast<size_t>(i)] = current_stride;
        current_stride *= shape_[static_cast<size_t>(i)];
    }
}

size_t Tensor::get_linear_offset(const std::vector<size_t>& indices) const {
    if (indices.size() != shape_.size()) {
        throw std::invalid_argument("Tensor: index rank does not match tensor rank.");
    }
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= shape_[i]) {
            throw std::out_of_range("Tensor: index out of bounds at dimension " + std::to_string(i));
        }
        offset += indices[i] * strides_[i];
    }
    return offset;
}

double Tensor::at(size_t linear_index) const {
    if (linear_index >= data_.size()) {
        throw std::out_of_range("Tensor::at: linear index out of bounds.");
    }
    return data_[linear_index];
}

double& Tensor::at(size_t linear_index) {
    if (linear_index >= data_.size()) {
        throw std::out_of_range("Tensor::at: linear index out of bounds.");
    }
    return data_[linear_index];
}

double Tensor::operator()(const std::vector<size_t>& indices) const {
    return data_[get_linear_offset(indices)];
}

double& Tensor::operator()(const std::vector<size_t>& indices) {
    return data_[get_linear_offset(indices)];
}

double Tensor::at(const std::vector<size_t>& indices) const {
    return data_.at(get_linear_offset(indices));
}

double& Tensor::at(const std::vector<size_t>& indices) {
    return data_.at(get_linear_offset(indices));
}

double Tensor::operator()(size_t row, size_t col) const {
    if (shape_.size() != 2) {
        throw std::invalid_argument("Tensor::operator(r, c) requires a rank-2 tensor.");
    }
    if (row >= shape_[0] || col >= shape_[1]) {
        throw std::out_of_range("Tensor::operator(r, c) coordinate out of bounds.");
    }
    return data_[row * strides_[0] + col * strides_[1]];
}

double& Tensor::operator()(size_t row, size_t col) {
    if (shape_.size() != 2) {
        throw std::invalid_argument("Tensor::operator(r, c) requires a rank-2 tensor.");
    }
    if (row >= shape_[0] || col >= shape_[1]) {
        throw std::out_of_range("Tensor::operator(r, c) coordinate out of bounds.");
    }
    return data_[row * strides_[0] + col * strides_[1]];
}

Tensor Tensor::reshape(const std::vector<size_t>& new_shape) const {
    size_t new_total = 1;
    if (new_shape.empty()) {
        new_total = 1;
    } else {
        for (size_t d : new_shape) {
            new_total *= d;
        }
    }
    if (new_total != data_.size()) {
        throw std::invalid_argument("Tensor::reshape: element count mismatch. Existing: " +
                                    std::to_string(data_.size()) + ", requested: " + std::to_string(new_total));
    }
    return Tensor(new_shape, data_);
}

Tensor Tensor::flatten() const {
    return reshape({data_.size()});
}

Tensor Tensor::transpose_2d() const {
    if (shape_.size() != 2) {
        throw std::invalid_argument("Tensor::transpose_2d requires a rank-2 matrix.");
    }
    size_t rows = shape_[0];
    size_t cols = shape_[1];
    Tensor result({cols, rows});
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            result(c, r) = (*this)(r, c);
        }
    }
    return result;
}

bool Tensor::can_broadcast(
    const std::vector<size_t>& shape_a,
    const std::vector<size_t>& shape_b,
    std::vector<size_t>& broadcasted_shape
) {
    size_t rank_a = shape_a.size();
    size_t rank_b = shape_b.size();
    size_t max_rank = std::max(rank_a, rank_b);
    broadcasted_shape.resize(max_rank);

    for (size_t i = 0; i < max_rank; ++i) {
        size_t dim_a = (i < rank_a) ? shape_a[rank_a - 1 - i] : 1;
        size_t dim_b = (i < rank_b) ? shape_b[rank_b - 1 - i] : 1;

        if (dim_a == dim_b) {
            broadcasted_shape[max_rank - 1 - i] = dim_a;
        } else if (dim_a == 1) {
            broadcasted_shape[max_rank - 1 - i] = dim_b;
        } else if (dim_b == 1) {
            broadcasted_shape[max_rank - 1 - i] = dim_a;
        } else {
            return false;
        }
    }
    return true;
}

Tensor Tensor::broadcast_to(const std::vector<size_t>& target_shape) const {
    if (shape_ == target_shape) {
        return *this;
    }
    std::vector<size_t> test_shape;
    if (!can_broadcast(shape_, target_shape, test_shape) || test_shape != target_shape) {
        throw std::invalid_argument("Tensor::broadcast_to: incompatible broadcast target shape.");
    }

    Tensor result(target_shape);
    size_t target_rank = target_shape.size();
    size_t src_rank = shape_.size();

    // Map each linear index in target to multi-index, map to src multi-index, and copy
    std::vector<size_t> target_idx(target_rank, 0);
    std::vector<size_t> src_idx(src_rank, 0);

    for (size_t i = 0; i < result.size(); ++i) {
        // Compute target multi-index
        size_t rem = i;
        for (size_t d = 0; d < target_rank; ++d) {
            target_idx[d] = rem / result.strides()[d];
            rem %= result.strides()[d];
        }

        // Map to source multi-index via trailing axis alignment
        for (size_t s = 0; s < src_rank; ++s) {
            size_t target_axis = target_rank - src_rank + s;
            if (shape_[s] == 1) {
                src_idx[s] = 0;
            } else {
                src_idx[s] = target_idx[target_axis];
            }
        }

        result[i] = (*this)(src_idx);
    }

    return result;
}

Tensor Tensor::operator+(const Tensor& other) const {
    if (shape_ == other.shape_) {
        Tensor res(shape_);
        for (size_t i = 0; i < data_.size(); ++i) {
            res[i] = data_[i] + other.data_[i];
        }
        return res;
    }
    std::vector<size_t> bcast_shape;
    if (!can_broadcast(shape_, other.shape_, bcast_shape)) {
        throw std::invalid_argument("Tensor::operator+: shapes cannot be broadcast.");
    }
    Tensor a_bc = broadcast_to(bcast_shape);
    Tensor b_bc = other.broadcast_to(bcast_shape);
    return a_bc + b_bc;
}

Tensor Tensor::operator-(const Tensor& other) const {
    if (shape_ == other.shape_) {
        Tensor res(shape_);
        for (size_t i = 0; i < data_.size(); ++i) {
            res[i] = data_[i] - other.data_[i];
        }
        return res;
    }
    std::vector<size_t> bcast_shape;
    if (!can_broadcast(shape_, other.shape_, bcast_shape)) {
        throw std::invalid_argument("Tensor::operator-: shapes cannot be broadcast.");
    }
    Tensor a_bc = broadcast_to(bcast_shape);
    Tensor b_bc = other.broadcast_to(bcast_shape);
    return a_bc - b_bc;
}

Tensor Tensor::operator*(const Tensor& other) const {
    if (shape_ == other.shape_) {
        Tensor res(shape_);
        for (size_t i = 0; i < data_.size(); ++i) {
            res[i] = data_[i] * other.data_[i];
        }
        return res;
    }
    std::vector<size_t> bcast_shape;
    if (!can_broadcast(shape_, other.shape_, bcast_shape)) {
        throw std::invalid_argument("Tensor::operator*: shapes cannot be broadcast.");
    }
    Tensor a_bc = broadcast_to(bcast_shape);
    Tensor b_bc = other.broadcast_to(bcast_shape);
    return a_bc * b_bc;
}

Tensor Tensor::operator/(const Tensor& other) const {
    if (shape_ == other.shape_) {
        Tensor res(shape_);
        for (size_t i = 0; i < data_.size(); ++i) {
            if (other.data_[i] == 0.0) {
                throw std::domain_error("Tensor::operator/: division by zero.");
            }
            res[i] = data_[i] / other.data_[i];
        }
        return res;
    }
    std::vector<size_t> bcast_shape;
    if (!can_broadcast(shape_, other.shape_, bcast_shape)) {
        throw std::invalid_argument("Tensor::operator/: shapes cannot be broadcast.");
    }
    Tensor a_bc = broadcast_to(bcast_shape);
    Tensor b_bc = other.broadcast_to(bcast_shape);
    return a_bc / b_bc;
}

Tensor& Tensor::operator+=(const Tensor& other) {
    *this = *this + other;
    return *this;
}

Tensor& Tensor::operator-=(const Tensor& other) {
    *this = *this - other;
    return *this;
}

Tensor& Tensor::operator*=(const Tensor& other) {
    *this = *this * other;
    return *this;
}

Tensor& Tensor::operator/=(const Tensor& other) {
    *this = *this / other;
    return *this;
}

Tensor Tensor::operator+(double scalar) const {
    Tensor res(shape_);
    for (size_t i = 0; i < data_.size(); ++i) {
        res[i] = data_[i] + scalar;
    }
    return res;
}

Tensor Tensor::operator-(double scalar) const {
    Tensor res(shape_);
    for (size_t i = 0; i < data_.size(); ++i) {
        res[i] = data_[i] - scalar;
    }
    return res;
}

Tensor Tensor::operator*(double scalar) const {
    Tensor res(shape_);
    for (size_t i = 0; i < data_.size(); ++i) {
        res[i] = data_[i] * scalar;
    }
    return res;
}

Tensor Tensor::operator/(double scalar) const {
    if (scalar == 0.0) {
        throw std::domain_error("Tensor::operator/: division by scalar zero.");
    }
    Tensor res(shape_);
    for (size_t i = 0; i < data_.size(); ++i) {
        res[i] = data_[i] / scalar;
    }
    return res;
}

Tensor operator+(double scalar, const Tensor& tensor) {
    return tensor + scalar;
}

Tensor operator-(double scalar, const Tensor& tensor) {
    Tensor res(tensor.shape());
    for (size_t i = 0; i < tensor.size(); ++i) {
        res[i] = scalar - tensor[i];
    }
    return res;
}

Tensor operator*(double scalar, const Tensor& tensor) {
    return tensor * scalar;
}

Tensor operator/(double scalar, const Tensor& tensor) {
    Tensor res(tensor.shape());
    for (size_t i = 0; i < tensor.size(); ++i) {
        if (tensor[i] == 0.0) {
            throw std::domain_error("Tensor: division by zero element in scalar division.");
        }
        res[i] = scalar / tensor[i];
    }
    return res;
}

double Tensor::dot(const Tensor& a, const Tensor& b) {
    if (a.rank() != 1 || b.rank() != 1) {
        throw std::invalid_argument("Tensor::dot requires both tensors to be 1D vectors.");
    }
    if (a.size() != b.size()) {
        throw std::invalid_argument("Tensor::dot: vector length mismatch.");
    }
    double result = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }
    return result;
}

Tensor Tensor::matmul(const Tensor& a, const Tensor& b) {
    // Case 1: Matrix x Matrix: (M x K) * (K x N) -> (M x N)
    if (a.rank() == 2 && b.rank() == 2) {
        size_t M = a.shape()[0];
        size_t K = a.shape()[1];
        size_t K2 = b.shape()[0];
        size_t N = b.shape()[1];
        if (K != K2) {
            throw std::invalid_argument("Tensor::matmul: inner dimensions must match (" +
                                        std::to_string(K) + " != " + std::to_string(K2) + ")");
        }
        Tensor C({M, N}, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < K; ++k) {
                double a_ik = a(i, k);
                for (size_t j = 0; j < N; ++j) {
                    C(i, j) += a_ik * b(k, j);
                }
            }
        }
        return C;
    }

    // Case 2: Matrix x Vector: (M x K) * (K) -> (M)
    if (a.rank() == 2 && b.rank() == 1) {
        size_t M = a.shape()[0];
        size_t K = a.shape()[1];
        if (K != b.size()) {
            throw std::invalid_argument("Tensor::matmul: matrix inner dimension (" +
                                        std::to_string(K) + ") does not match vector length (" +
                                        std::to_string(b.size()) + ")");
        }
        Tensor c({M}, 0.0);
        for (size_t i = 0; i < M; ++i) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += a(i, k) * b[k];
            }
            c[i] = sum;
        }
        return c;
    }

    // Case 3: Vector x Matrix: (K) * (K x N) -> (N)
    if (a.rank() == 1 && b.rank() == 2) {
        size_t K = a.size();
        size_t K2 = b.shape()[0];
        size_t N = b.shape()[1];
        if (K != K2) {
            throw std::invalid_argument("Tensor::matmul: vector length (" +
                                        std::to_string(K) + ") does not match matrix rows (" +
                                        std::to_string(K2) + ")");
        }
        Tensor c({N}, 0.0);
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += a[k] * b(k, j);
            }
            c[j] = sum;
        }
        return c;
    }

    throw std::invalid_argument("Tensor::matmul supports (Matrix x Matrix), (Matrix x Vector), and (Vector x Matrix).");
}

double Tensor::sum() const {
    return std::accumulate(data_.begin(), data_.end(), 0.0);
}

double Tensor::mean() const {
    if (data_.empty()) {
        throw std::domain_error("Tensor::mean: cannot compute mean of empty tensor.");
    }
    return sum() / static_cast<double>(data_.size());
}

double Tensor::norm_frobenius() const {
    double sq_sum = 0.0;
    for (double v : data_) {
        sq_sum += v * v;
    }
    return std::sqrt(sq_sum);
}

double Tensor::max() const {
    if (data_.empty()) {
        throw std::domain_error("Tensor::max: cannot compute max of empty tensor.");
    }
    return *std::max_element(data_.begin(), data_.end());
}

double Tensor::min() const {
    if (data_.empty()) {
        throw std::domain_error("Tensor::min: cannot compute min of empty tensor.");
    }
    return *std::min_element(data_.begin(), data_.end());
}

bool Tensor::is_approx(const Tensor& other, double atol, double rtol) const {
    if (shape_ != other.shape_) {
        return false;
    }
    for (size_t i = 0; i < data_.size(); ++i) {
        double diff = std::abs(data_[i] - other.data_[i]);
        double tol = atol + rtol * std::abs(other.data_[i]);
        if (diff > tol) {
            return false;
        }
    }
    return true;
}

std::string Tensor::to_string(bool summary) const {
    std::ostringstream oss;
    oss << "Tensor(shape=[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        oss << shape_[i] << (i + 1 < shape_.size() ? ", " : "");
    }
    oss << "], data=";

    if (empty()) {
        oss << "[])";
        return oss.str();
    }

    if (rank() == 1) {
        oss << "[";
        size_t print_count = summary ? std::min(size(), size_t(8)) : size();
        for (size_t i = 0; i < print_count; ++i) {
            oss << std::fixed << std::setprecision(4) << data_[i] << (i + 1 < print_count ? ", " : "");
        }
        if (summary && size() > print_count) {
            oss << ", ... (" << size() << " total)";
        }
        oss << "])";
    } else if (rank() == 2) {
        oss << "[\n";
        size_t rows = shape_[0];
        size_t cols = shape_[1];
        size_t max_r = summary ? std::min(rows, size_t(6)) : rows;
        size_t max_c = summary ? std::min(cols, size_t(6)) : cols;

        for (size_t r = 0; r < max_r; ++r) {
            oss << "  [";
            for (size_t c = 0; c < max_c; ++c) {
                oss << std::setw(9) << std::fixed << std::setprecision(4) << (*this)(r, c)
                    << (c + 1 < max_c ? ", " : "");
            }
            if (summary && cols > max_c) {
                oss << ", ...";
            }
            oss << "]" << (r + 1 < max_r ? ",\n" : "\n");
        }
        if (summary && rows > max_r) {
            oss << "  ...\n";
        }
        oss << "])";
    } else {
        // Multi-rank generic view
        oss << "[";
        size_t print_count = summary ? std::min(size(), size_t(10)) : size();
        for (size_t i = 0; i < print_count; ++i) {
            oss << std::fixed << std::setprecision(4) << data_[i] << (i + 1 < print_count ? ", " : "");
        }
        if (summary && size() > print_count) {
            oss << ", ... (" << size() << " elements)";
        }
        oss << "])";
    }
    return oss.str();
}

void Tensor::to_csv(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("Tensor::to_csv: failed to open output file: " + filepath);
    }
    ofs << std::setprecision(10);
    if (rank() == 1) {
        for (size_t i = 0; i < size(); ++i) {
            ofs << data_[i] << "\n";
        }
    } else if (rank() == 2) {
        size_t rows = shape_[0];
        size_t cols = shape_[1];
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                ofs << (*this)(r, c) << (c + 1 < cols ? "," : "");
            }
            ofs << "\n";
        }
    } else {
        // Flattened with header
        ofs << "flat_index,value\n";
        for (size_t i = 0; i < size(); ++i) {
            ofs << i << "," << data_[i] << "\n";
        }
    }
}

Tensor Tensor::from_csv(const std::string& filepath) {
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) {
        throw std::runtime_error("Tensor::from_csv: failed to open input file: " + filepath);
    }
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string val_str;
        std::vector<double> row;
        while (std::getline(ss, val_str, ',')) {
            if (!val_str.empty()) {
                row.push_back(std::stod(val_str));
            }
        }
        if (!row.empty()) {
            rows.push_back(row);
        }
    }
    return from_2d(rows);
}

std::ostream& operator<<(std::ostream& os, const Tensor& tensor) {
    os << tensor.to_string(false);
    return os;
}

} // namespace roadguard::fundamentals
