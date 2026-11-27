#include "roadguard/fundamentals/convolution.hpp"
#include <stdexcept>
#include <cmath>

namespace roadguard::fundamentals {

Tensor Conv2D::apply_padding(const Tensor& input, size_t pad_h, size_t pad_w) {
    if (input.shape().size() != 2) {
        throw std::invalid_argument("Conv2D::apply_padding: input must be a 2D tensor [H, W].");
    }

    size_t in_h = input.shape()[0];
    size_t in_w = input.shape()[1];

    if (pad_h == 0 && pad_w == 0) {
        return input;
    }

    size_t padded_h = in_h + 2 * pad_h;
    size_t padded_w = in_w + 2 * pad_w;

    Tensor padded({padded_h, padded_w}, 0.0);
    for (size_t r = 0; r < in_h; ++r) {
        for (size_t c = 0; c < in_w; ++c) {
            padded.at({r + pad_h, c + pad_w}) = input.at({r, c});
        }
    }
    return padded;
}

Tensor Conv2D::forward(
    const Tensor& input,
    const Tensor& kernel,
    const Conv2DConfig& config,
    std::vector<Conv2DStepRecord>* trace
) {
    if (input.shape().size() != 2) {
        throw std::invalid_argument("Conv2D::forward: input must be a 2D tensor [H, W].");
    }
    if (kernel.shape().size() != 2) {
        throw std::invalid_argument("Conv2D::forward: kernel must be a 2D tensor [Kh, Kw].");
    }
    if (config.stride_h == 0 || config.stride_w == 0) {
        throw std::invalid_argument("Conv2D::forward: strides must be strictly positive.");
    }

    Tensor padded = apply_padding(input, config.pad_h, config.pad_w);

    size_t pad_h_total = padded.shape()[0];
    size_t pad_w_total = padded.shape()[1];
    size_t kh = kernel.shape()[0];
    size_t kw = kernel.shape()[1];

    if (pad_h_total < kh || pad_w_total < kw) {
        throw std::invalid_argument("Conv2D::forward: padded input dimensions smaller than kernel.");
    }

    size_t out_h = (pad_h_total - kh) / config.stride_h + 1;
    size_t out_w = (pad_w_total - kw) / config.stride_w + 1;

    Tensor output({out_h, out_w}, 0.0);

    if (trace) {
        trace->clear();
        trace->reserve(out_h * out_w);
    }

    for (size_t r = 0; r < out_h; ++r) {
        for (size_t c = 0; c < out_w; ++c) {
            size_t in_start_r = r * config.stride_h;
            size_t in_start_c = c * config.stride_w;

            double mac_sum = 0.0;
            std::vector<double> patch;
            std::vector<double> k_weights;
            std::vector<double> products;

            if (trace) {
                patch.reserve(kh * kw);
                k_weights.reserve(kh * kw);
                products.reserve(kh * kw);
            }

            for (size_t kr = 0; kr < kh; ++kr) {
                for (size_t kc = 0; kc < kw; ++kc) {
                    double in_val = padded.at({in_start_r + kr, in_start_c + kc});
                    double k_val = kernel.at({kr, kc});
                    double prod = in_val * k_val;
                    mac_sum += prod;

                    if (trace) {
                        patch.push_back(in_val);
                        k_weights.push_back(k_val);
                        products.push_back(prod);
                    }
                }
            }

            output.at({r, c}) = mac_sum;

            if (trace) {
                trace->push_back(Conv2DStepRecord{
                    r, c, mac_sum, patch, k_weights, products
                });
            }
        }
    }

    return output;
}

Tensor Conv3D::forward(
    const Tensor& input,
    const Tensor& kernel,
    const Conv3DConfig& config,
    std::vector<Conv3DStepRecord>* trace
) {
    if (input.shape().size() != 3) {
        throw std::invalid_argument("Conv3D::forward: input must be a 3D tensor [D, H, W].");
    }
    if (kernel.shape().size() != 3) {
        throw std::invalid_argument("Conv3D::forward: kernel must be a 3D tensor [Kd, Kh, Kw].");
    }
    if (config.stride_d == 0 || config.stride_h == 0 || config.stride_w == 0) {
        throw std::invalid_argument("Conv3D::forward: strides must be strictly positive.");
    }

    size_t in_d = input.shape()[0];
    size_t in_h = input.shape()[1];
    size_t in_w = input.shape()[2];

    size_t kd = kernel.shape()[0];
    size_t kh = kernel.shape()[1];
    size_t kw = kernel.shape()[2];

    // Padding (simplified zero pad in-place logic)
    size_t pad_d_total = in_d + 2 * config.pad_d;
    size_t pad_h_total = in_h + 2 * config.pad_h;
    size_t pad_w_total = in_w + 2 * config.pad_w;

    if (pad_d_total < kd || pad_h_total < kh || pad_w_total < kw) {
        throw std::invalid_argument("Conv3D::forward: padded input dimensions smaller than kernel.");
    }

    size_t out_d = (pad_d_total - kd) / config.stride_d + 1;
    size_t out_h = (pad_h_total - kh) / config.stride_h + 1;
    size_t out_w = (pad_w_total - kw) / config.stride_w + 1;

    Tensor output({out_d, out_h, out_w}, 0.0);

    if (trace) {
        trace->clear();
        trace->reserve(out_d * out_h * out_w);
    }

    for (size_t d = 0; d < out_d; ++d) {
        for (size_t r = 0; r < out_h; ++r) {
            for (size_t c = 0; c < out_w; ++c) {
                size_t start_d = d * config.stride_d;
                size_t start_r = r * config.stride_h;
                size_t start_c = c * config.stride_w;

                double mac_sum = 0.0;

                for (size_t id = 0; id < kd; ++id) {
                    for (size_t ir = 0; ir < kh; ++ir) {
                        for (size_t ic = 0; ic < kw; ++ic) {
                            // Check boundary padding
                            size_t cur_d = start_d + id;
                            size_t cur_r = start_r + ir;
                            size_t cur_c = start_c + ic;

                            double in_val = 0.0;
                            if (cur_d >= config.pad_d && cur_d < config.pad_d + in_d &&
                                cur_r >= config.pad_h && cur_r < config.pad_h + in_h &&
                                cur_c >= config.pad_w && cur_c < config.pad_w + in_w) {
                                in_val = input.at({cur_d - config.pad_d, cur_r - config.pad_h, cur_c - config.pad_w});
                            }
                            double k_val = kernel.at({id, ir, ic});
                            mac_sum += in_val * k_val;
                        }
                    }
                }

                output.at({d, r, c}) = mac_sum;

                if (trace) {
                    trace->push_back(Conv3DStepRecord{d, r, c, mac_sum});
                }
            }
        }
    }

    return output;
}

} // namespace roadguard::fundamentals
