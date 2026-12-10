// ============================================================================
// gsv_cpp —— src/model/compare.cpp
// ============================================================================
#include "model/compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsv::model {
namespace {

bool is_integer_tensor(const torch::Tensor& tensor) {
    switch (tensor.scalar_type()) {
        case torch::kBool:
        case torch::kByte:
        case torch::kChar:
        case torch::kShort:
        case torch::kInt:
        case torch::kLong:
            return true;
        default:
            return false;
    }
}

}  // namespace

std::string shape_string(const torch::Tensor& tensor) {
    std::ostringstream out;
    out << '[';
    const c10::IntArrayRef sizes = tensor.sizes();
    for (std::size_t index = 0; index < sizes.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << sizes[index];
    }
    out << ']';
    return out.str();
}

std::string dtype_string(const torch::Tensor& tensor) {
    switch (tensor.scalar_type()) {
        case torch::kFloat32:
            return "float32";
        case torch::kFloat64:
            return "float64";
        case torch::kFloat16:
            return "float16";
        case torch::kBFloat16:
            return "bfloat16";
        case torch::kInt64:
            return "int64";
        case torch::kInt32:
            return "int32";
        case torch::kInt16:
            return "int16";
        case torch::kInt8:
            return "int8";
        case torch::kUInt8:
            return "uint8";
        case torch::kBool:
            return "bool";
        default:
            return "dtype(" + std::to_string(static_cast<int>(tensor.scalar_type())) + ")";
    }
}

std::string TensorDiff::summary() const {
    std::ostringstream out;
    if (!shape_matches) {
        out << "shape 不一致 actual=" << actual_shape << " expected=" << expected_shape;
        return out.str();
    }
    if (integer) {
        out << "int_mismatch=" << mismatch_count << " shape=" << actual_shape << " dtype=" << actual_dtype;
        if (actual_dtype != expected_dtype) {
            out << " expected_dtype=" << expected_dtype;
        }
        return out.str();
    }
    char buffer[160];
    std::snprintf(buffer, sizeof(buffer), "max_err=%.3e mean_err=%.3e", max_abs_diff, mean_abs_diff);
    out << buffer;
    if (has_snr) {
        std::snprintf(buffer, sizeof(buffer), " snr=%.1f dB", snr_db);
        out << buffer;
    }
    out << " shape=" << actual_shape << " dtype=" << actual_dtype;
    return out.str();
}

TensorDiff compare_tensors(const torch::Tensor& actual, const torch::Tensor& expected) {
    TensorDiff diff;
    diff.actual_shape = shape_string(actual);
    diff.expected_shape = shape_string(expected);
    diff.actual_dtype = dtype_string(actual);
    diff.expected_dtype = dtype_string(expected);
    diff.shape_matches = actual.sizes() == expected.sizes();
    diff.integer = is_integer_tensor(actual) || is_integer_tensor(expected);
    if (!diff.shape_matches) {
        return diff;
    }
    const torch::Tensor actual_cpu = actual.to(torch::kCPU).contiguous();
    const torch::Tensor expected_cpu = expected.to(torch::kCPU).contiguous();
    if (actual_cpu.numel() == 0) {
        return diff;
    }
    if (diff.integer) {
        const torch::Tensor actual_long = actual_cpu.to(torch::kLong);
        const torch::Tensor expected_long = expected_cpu.to(torch::kLong);
        diff.mismatch_count = actual_long.ne(expected_long).sum().item<std::int64_t>();
        if (diff.mismatch_count != 0) {
            diff.max_abs_diff = (actual_long - expected_long).abs().max().item<double>();
        }
        return diff;
    }
    const torch::Tensor actual_double = actual_cpu.to(torch::kFloat64);
    const torch::Tensor expected_double = expected_cpu.to(torch::kFloat64);
    const torch::Tensor delta = (actual_double - expected_double).abs();
    diff.max_abs_diff = delta.max().item<double>();
    diff.mean_abs_diff = delta.mean().item<double>();
    diff.rms_diff = std::sqrt((delta * delta).mean().item<double>());
    diff.signal_rms = std::sqrt((expected_double * expected_double).mean().item<double>());
    if (diff.signal_rms > 0.0 && diff.rms_diff > 0.0) {
        diff.snr_db = 20.0 * std::log10(diff.signal_rms / diff.rms_diff);
        diff.has_snr = true;
    }
    return diff;
}

std::string int_mismatch_report(const torch::Tensor& actual, const torch::Tensor& expected, std::size_t limit) {
    const torch::Tensor actual_flat = actual.to(torch::kCPU).to(torch::kLong).contiguous().flatten();
    const torch::Tensor expected_flat = expected.to(torch::kCPU).to(torch::kLong).contiguous().flatten();
    std::ostringstream out;
    out << "        长度 actual=" << actual_flat.numel() << " expected=" << expected_flat.numel();

    if (actual_flat.sizes() != expected_flat.sizes()) {
        // 长度不同时逐位比较到较短的一侧
    }
    const std::int64_t common = std::min(actual_flat.numel(), expected_flat.numel());
    const std::int64_t* actual_ptr = actual_flat.data_ptr<std::int64_t>();
    const std::int64_t* expected_ptr = expected_flat.data_ptr<std::int64_t>();
    std::int64_t total_diff = 0;
    std::int64_t shown = 0;
    std::ostringstream details;
    for (std::int64_t index = 0; index < common; ++index) {
        if (actual_ptr[index] == expected_ptr[index]) {
            continue;
        }
        ++total_diff;
        if (shown < static_cast<std::int64_t>(limit)) {
            details << " idx=" << index << " actual=" << actual_ptr[index] << " expected=" << expected_ptr[index];
            ++shown;
        }
    }
    out << " 不一致(重叠区)=" << total_diff;
    if (total_diff > 0) {
        out << " 前 " << shown << " 个:" << details.str();
    }
    return out.str();
}

}  // namespace gsv::model
