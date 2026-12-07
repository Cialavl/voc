#pragma once
// 请求参数读取：GET query / JSON body / multipart 表单统一收敛成 boost::json::object，
// 再用 Params 做带错误信息与类型容错的读取。非法类型/取值抛 HttpError(400)，
// 由 server.cpp 统一转成 {message} JSON 错误响应。
#include <boost/json.hpp>

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace rvc::api {

/// 统一 HTTP 错误：status（400/404/405/413/415/500/501/503）+ message。
class HttpError : public std::runtime_error {
 public:
    HttpError(int status, std::string message)
        : std::runtime_error(std::move(message)), status_(status) {}

    [[nodiscard]] int status() const noexcept { return status_; }

 private:
    int status_;
};

[[noreturn]] inline void fail(int status, std::string message) {
    throw HttpError(status, std::move(message));
}

/// 只读参数视图（key -> boost::json::value）。
/// 字符串字段同时接受 JSON 字符串与 JSON 数字；数字字段接受 JSON 数字或数字字符串
/// （GET query 全部是字符串）；布尔字段接受 true/false、0/1、"true"/"false" 等。
class Params {
 public:
    explicit Params(const boost::json::object& values) : values_(&values) {}

    [[nodiscard]] const boost::json::object& raw() const { return *values_; }

    [[nodiscard]] bool contains(std::string_view key) const {
        const auto* value = values_->if_contains(key);
        return value != nullptr && !value->is_null();
    }

    [[nodiscard]] std::string string(std::string_view key, std::string fallback = {}) const {
        const auto* value = values_->if_contains(key);
        if (value == nullptr || value->is_null()) return fallback;
        if (value->is_string()) return to_string(value->as_string());
        if (value->is_bool()) return value->as_bool() ? "true" : "false";
        if (value->is_int64()) return std::to_string(value->as_int64());
        if (value->is_uint64()) return std::to_string(value->as_uint64());
        if (value->is_double()) return std::format("{}", value->as_double());
        fail(400, std::format("参数 {} 需要字符串", key));
    }

    [[nodiscard]] std::optional<std::string> optional_string(std::string_view key) const {
        if (!contains(key)) return std::nullopt;
        return string(key);
    }

    [[nodiscard]] int64_t integer(std::string_view key, int64_t fallback) const {
        const auto* value = values_->if_contains(key);
        if (value == nullptr || value->is_null()) return fallback;
        if (value->is_int64()) return value->as_int64();
        if (value->is_uint64()) {
            const auto number = value->as_uint64();
            if (number > static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max())) {
                fail(400, std::format("参数 {} 超出 int64 范围", key));
            }
            return static_cast<int64_t>(number);
        }
        if (value->is_double()) {
            const double number = value->as_double();
            if (!std::isfinite(number) || number != std::trunc(number)) {
                fail(400, std::format("参数 {} 需要整数", key));
            }
            return static_cast<int64_t>(number);
        }
        if (value->is_string()) {
            const auto text = to_string(value->as_string());
            int64_t number = 0;
            const auto* end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, number);
            if (parsed.ec == std::errc{} && parsed.ptr == end) return number;
            fail(400, std::format("参数 {} 不是合法整数：{}", key, text));
        }
        fail(400, std::format("参数 {} 需要整数", key));
    }

    [[nodiscard]] std::optional<int64_t> optional_integer(std::string_view key) const {
        if (!contains(key)) return std::nullopt;
        return integer(key, 0);
    }

    [[nodiscard]] double number(std::string_view key, double fallback) const {
        const auto* value = values_->if_contains(key);
        if (value == nullptr || value->is_null()) return fallback;
        if (value->is_int64()) return static_cast<double>(value->as_int64());
        if (value->is_uint64()) return static_cast<double>(value->as_uint64());
        if (value->is_double()) return value->as_double();
        if (value->is_string()) {
            const auto text = to_string(value->as_string());
            double number = 0.0;
            const auto* end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, number);
            if (parsed.ec == std::errc{} && parsed.ptr == end) return number;
            fail(400, std::format("参数 {} 不是合法数字：{}", key, text));
        }
        fail(400, std::format("参数 {} 需要数字", key));
    }

    [[nodiscard]] std::optional<double> optional_number(std::string_view key) const {
        if (!contains(key)) return std::nullopt;
        return number(key, 0.0);
    }

    [[nodiscard]] bool boolean(std::string_view key, bool fallback) const {
        const auto* value = values_->if_contains(key);
        if (value == nullptr || value->is_null()) return fallback;
        if (value->is_bool()) return value->as_bool();
        if (value->is_int64()) return value->as_int64() != 0;
        if (value->is_uint64()) return value->as_uint64() != 0;
        if (value->is_string()) {
            auto text = to_string(value->as_string());
            for (char& ch : text) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            if (text == "true" || text == "1" || text == "yes" || text == "on") return true;
            if (text == "false" || text == "0" || text == "no" || text == "off" || text.empty()) {
                return false;
            }
            fail(400, std::format("参数 {} 不是合法布尔值：{}", key, text));
        }
        fail(400, std::format("参数 {} 需要布尔值", key));
    }

 private:
    static std::string to_string(const boost::json::string& text) {
        return {text.data(), text.size()};
    }
    const boost::json::object* values_;
};

}  // namespace rvc::api
