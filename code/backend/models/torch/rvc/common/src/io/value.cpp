module;
#include <torch/types.h>

module rvc.io;
import std;

extern "C++" {
namespace rvc::io {
namespace {

[[noreturn]] void fail(const char* message) {
    throw std::runtime_error(message);
}

}  // namespace

void Value::check(Kind expected, const char* what) const {
    if (kind_ != expected) {
        throw std::runtime_error(std::format("value is not a {} (kind={})", what, static_cast<int>(kind_)));
    }
}

int64_t Value::as_int() const {
    if (kind_ == Kind::Int) {
        return int_;
    }
    if (kind_ == Kind::Bool) {
        return bool_ ? 1 : 0;
    }
    throw std::runtime_error("value is not an int");
}

double Value::as_double() const {
    if (kind_ == Kind::Double) {
        return double_;
    }
    if (kind_ == Kind::Int) {
        return static_cast<double>(int_);
    }
    throw std::runtime_error("value is not a float");
}

const std::vector<Value>& Value::as_sequence() const {
    if (!is_sequence()) {
        fail("value is not a list/tuple");
    }
    return *list_;
}

std::vector<Value>& Value::as_sequence_mut() {
    if (!is_sequence()) {
        fail("value is not a list/tuple");
    }
    return *list_;
}

const std::vector<std::pair<Value, Value>>& Value::as_dict() const {
    if (!is_dict()) {
        fail("value is not a dict");
    }
    return *dict_;
}

std::vector<std::pair<Value, Value>>& Value::as_dict_mut() {
    if (!is_dict()) {
        fail("value is not a dict");
    }
    return *dict_;
}

void Value::append(Value item) {
    as_sequence_mut().push_back(std::move(item));
}

void Value::set(Value key, Value item) {
    auto& entries = as_dict_mut();
    for (auto& entry : entries) {
        if (entry.first.kind() == key.kind()) {
            if (key.is_string() && entry.first.as_string() == key.as_string()) {
                entry.second = std::move(item);
                return;
            }
            if (key.is_int() && entry.first.as_int() == key.as_int()) {
                entry.second = std::move(item);
                return;
            }
        }
    }
    entries.emplace_back(std::move(key), std::move(item));
}

const Value* Value::find(std::string_view key) const {
    if (!is_dict()) {
        return nullptr;
    }
    for (const auto& entry : *dict_) {
        if (entry.first.is_string() && entry.first.as_string() == key) {
            return &entry.second;
        }
    }
    return nullptr;
}

namespace {

std::string quote(const std::string& text) {
    std::string out = "\"";
    for (char ch : text) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            default: out += ch; break;
        }
    }
    out += "\"";
    return out;
}

}  // namespace

std::string Value::debug(int depth) const {
    if (depth > 3) {
        return "...";
    }
    switch (kind_) {
        case Kind::Null: return "None";
        case Kind::Bool: return bool_ ? "True" : "False";
        case Kind::Int: return std::to_string(int_);
        case Kind::Double: return std::format("{}", double_);
        case Kind::String: return quote(str_);
        case Kind::Path: return "Path(" + quote(str_) + ")";
        case Kind::Bytes: return "<bytes " + std::to_string(str_.size()) + ">";
        case Kind::Tensor: {
            std::string out = "Tensor(";
            const auto& sizes = tensor_.sizes();
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (i) out += ", ";
                out += std::to_string(sizes[i]);
            }
            out += ")";
            return out;
        }
        case Kind::Global: return module_ + "." + name_;
        case Kind::List:
        case Kind::Tuple: {
            const char open = kind_ == Kind::List ? '[' : '(';
            const char close = kind_ == Kind::List ? ']' : ')';
            std::string out(1, open);
            const auto& items = *list_;
            for (size_t i = 0; i < items.size() && i < 16; ++i) {
                if (i) out += ", ";
                out += items[i].debug(depth + 1);
            }
            if (items.size() > 16) out += ", ...";
            out += close;
            return out;
        }
        case Kind::Dict: {
            std::string out = "{";
            const auto& entries = *dict_;
            size_t shown = 0;
            for (const auto& entry : entries) {
                if (shown) out += ", ";
                out += entry.first.debug(depth + 1) + ": " + entry.second.debug(depth + 1);
                if (++shown >= 8) {
                    if (entries.size() > shown) out += ", ...";
                    break;
                }
            }
            out += "}";
            return out;
        }
    }
    return "<invalid>";
}

}  // namespace rvc::io
} // extern "C++"
