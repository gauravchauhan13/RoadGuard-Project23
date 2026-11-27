#include "roadguard/fundamentals/svd.hpp"
#include <cmath>
#include <numeric>
#include <algorithm>
#include <stdexcept>

namespace roadguard::fundamentals {

Tensor SvdResult::reconstruction() const {
    size_t M = U.shape()[0];
    size_t k = S.size();
    size_t N = Vt.shape()[1];

    Tensor recon({M, N}, 0.0);
    for (size_t i = 0; i < M; ++i) {
        for (size_t p = 0; p < k; ++p) {
            double u_ip_s = U(i, p) * S[p];
            for (size_t j = 0; j < N; ++j) {
                recon(i, j) += u_ip_s * Vt(p, j);
            }
        }
    }
    return recon;
}

Tensor SvdResult::low_rank_approximation(size_t rank) const {
    size_t M = U.shape()[0];
    size_t k = S.size();
    size_t N = Vt.shape()[1];
    size_t r = std::min(rank, k);

    Tensor approx({M, N}, 0.0);
    for (size_t i = 0; i < M; ++i) {
        for (size_t p = 0; p < r; ++p) {
            double u_ip_s = U(i, p) * S[p];
            for (size_t j = 0; j < N; ++j) {
                approx(i, j) += u_ip_s * Vt(p, j);
            }
        }
    }
    return approx;
}

double SvdResult::reconstruction_error(const Tensor& original) const {
    Tensor recon = reconstruction();
    return (original - recon).norm_frobenius();
}

std::vector<double> SvdResult::cumulative_energy() const {
    size_t k = S.size();
    if (k == 0) return {};

    double total_sq = 0.0;
    for (size_t i = 0; i < k; ++i) {
        total_sq += S[i] * S[i];
    }
    if (total_sq == 0.0) {
        return std::vector<double>(k, 1.0);
    }

    std::vector<double> energy(k, 0.0);
    double running_sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        running_sum += S[i] * S[i];
        energy[i] = running_sum / total_sq;
    }
    return energy;
}

SvdResult SvdDecomposition::decompose(
    const Tensor& matrix,
    size_t max_iterations,
    double tolerance
) {
    if (matrix.rank() != 2) {
        throw std::invalid_argument("SvdDecomposition::decompose: input must be a rank-2 matrix.");
    }

    size_t M = matrix.shape()[0];
    size_t N = matrix.shape()[1];

    if (M == 0 || N == 0) {
        return SvdResult{Tensor({M, 0}), Tensor({0}), Tensor({0, N})};
    }

    // Branch 1: Tall or Square Matrix (M >= N)
    if (M >= N) {
        Tensor B = matrix; // M x N working copy
        Tensor V({N, N}, 0.0);
        for (size_t i = 0; i < N; ++i) {
            V(i, i) = 1.0;
        }

        // Jacobi sweeps
        for (size_t sweep = 0; sweep < max_iterations; ++sweep) {
            double max_offdiag = 0.0;

            for (size_t p = 0; p < N - 1; ++p) {
                for (size_t q = p + 1; q < N; ++q) {
                    double alpha = 0.0;
                    double beta = 0.0;
                    double gamma = 0.0;

                    for (size_t r = 0; r < M; ++r) {
                        double bp = B(r, p);
                        double bq = B(r, q);
                        alpha += bp * bp;
                        beta += bq * bq;
                        gamma += bp * bq;
                    }

                    double denom = std::sqrt(alpha * beta);
                    if (denom > 1e-15) {
                        double rel_err = std::abs(gamma) / denom;
                        if (rel_err > max_offdiag) {
                            max_offdiag = rel_err;
                        }
                    }

                    if (denom <= 1e-15 || std::abs(gamma) < tolerance * denom) {
                        continue;
                    }

                    double zeta = (beta - alpha) / (2.0 * gamma);
                    double t = 0.0;
                    if (zeta >= 0.0) {
                        t = 1.0 / (zeta + std::sqrt(1.0 + zeta * zeta));
                    } else {
                        t = -1.0 / (-zeta + std::sqrt(1.0 + zeta * zeta));
                    }

                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;

                    // Rotate columns p and q of B
                    for (size_t r = 0; r < M; ++r) {
                        double bp = B(r, p);
                        double bq = B(r, q);
                        B(r, p) = c * bp - s * bq;
                        B(r, q) = s * bp + c * bq;
                    }

                    // Rotate columns p and q of V
                    for (size_t r = 0; r < N; ++r) {
                        double vp = V(r, p);
                        double vq = V(r, q);
                        V(r, p) = c * vp - s * vq;
                        V(r, q) = s * vp + c * vq;
                    }
                }
            }

            if (max_offdiag < tolerance) {
                break;
            }
        }

        // Compute singular values and build U
        std::vector<double> raw_s(N, 0.0);
        Tensor U({M, N}, 0.0);

        for (size_t j = 0; j < N; ++j) {
            double col_norm_sq = 0.0;
            for (size_t r = 0; r < M; ++r) {
                col_norm_sq += B(r, j) * B(r, j);
            }
            double sigma = std::sqrt(col_norm_sq);
            raw_s[j] = sigma;

            if (sigma > 1e-14) {
                for (size_t r = 0; r < M; ++r) {
                    U(r, j) = B(r, j) / sigma;
                }
            } else {
                for (size_t r = 0; r < M; ++r) {
                    U(r, j) = 0.0;
                }
            }
        }

        // Sort singular values descending
        std::vector<size_t> perm(N);
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&raw_s](size_t a, size_t b) {
            return raw_s[a] > raw_s[b];
        });

        std::vector<double> sorted_s(N);
        Tensor sorted_U({M, N}, 0.0);
        Tensor Vt({N, N}, 0.0);

        for (size_t j = 0; j < N; ++j) {
            size_t orig_idx = perm[j];
            sorted_s[j] = raw_s[orig_idx];

            for (size_t r = 0; r < M; ++r) {
                sorted_U(r, j) = U(r, orig_idx);
            }
            for (size_t r = 0; r < N; ++r) {
                Vt(j, r) = V(r, orig_idx); // Vt row j is V column orig_idx
            }
        }

        return SvdResult{sorted_U, Tensor({N}, sorted_s), Vt};
    }

    // Branch 2: Wide Matrix (M < N)
    // SVD of A^T: A^T = U_t * S_t * Vt_t (size N x M, N > M)
    Tensor A_t = matrix.transpose_2d();
    SvdResult res_t = decompose(A_t, max_iterations, tolerance);

    // A = (A^T)^T = (U_t * S_t * Vt_t)^T = (Vt_t)^T * S_t * (U_t)^T
    // U = (Vt_t)^T (M x M)
    // S = S_t (M)
    // Vt = (U_t)^T (M x N)
    Tensor U = res_t.Vt.transpose_2d();
    Tensor S = res_t.S;
    Tensor Vt = res_t.U.transpose_2d();

    return SvdResult{U, S, Vt};
}

} // namespace roadguard::fundamentals
