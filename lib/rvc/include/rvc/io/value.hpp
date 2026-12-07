#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rvc::io {

/// torch.save 反序列化后的通用值。
///
/// pickle 支持的对象都在这里：None/bool/int/float/str/bytes/list/tuple/dict/tensor/global。
/// 容器用 shared_ptr 表示，拷贝 Value 是浅拷贝（与 Python 对象引用语义一致），
/// 因此 unpickler 里的 APPEND/SETITEM 可以直接原地修改。
class Value {
 public:
    enum class Kind { Null, Bool, Int, Double, String, Bytes, List, Tuple, Dict, Tensor, Global, Path };

    Value() = default;

    static Value null() { return Value{}; }
    static Value boolean(bool v) { Value x; x.kind_ = Kind::Bool; x.bool_ = v; return x; }
    static Value integer(int64_t v) { Value x; x.kind_ = Kind::Int; x.int_ = v; return x; }
    static Value real(double v) { Value x; x.kind_ = Kind::Double; x.double_ = v; return x; }
    static Value string(std::string v) { Value x; x.kind_ = Kind::String; x.str_ = std::move(v); return x; }
    static Value path(std::string v) { Value x; x.kind_ = Kind::Path; x.str_ = std::move(v); return x; }
    static Value bytes(std::string v) { Value x; x.kind_ = Kind::Bytes; x.str_ = std::move(v); return x; }
    static Value global(std::string module, std::string name) {
        Value x;
        x.kind_ = Kind::Global;
        x.module_ = std::move(module);
        x.name_ = std::move(name);
        return x;
    }
    static Value list(std::vector<Value> items) {
        Value x;
        x.kind_ = Kind::List;
        x.list_ = std::make_shared<std::vector<Value>>(std::move(items));
        return x;
    }
    static Value tuple(std::vector<Value> items) {
        Value x;
        x.kind_ = Kind::Tuple;
        x.list_ = std::make_shared<std::vector<Value>>(std::move(items));
        return x;
    }
    static Value dict() {
        Value x;
        x.kind_ = Kind::Dict;
        x.dict_ = std::make_shared<std::vector<std::pair<Value, Value>>>();
        return x;
    }
    static Value dict(std::vector<std::pair<Value, Value>> items) {
        Value x;
        x.kind_ = Kind::Dict;
        x.dict_ = std::make_shared<std::vector<std::pair<Value, Value>>>(std::move(items));
        return x;
    }
    static Value tensor(torch::Tensor t) { Value x; x.kind_ = Kind::Tensor; x.tensor_ = std::move(t); return x; }

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }
    bool is_bool() const { return kind_ == Kind::Bool; }
    bool is_int() const { return kind_ == Kind::Int; }
    bool is_double() const { return kind_ == Kind::Double; }
    bool is_string() const { return kind_ == Kind::String; }
    bool is_bytes() const { return kind_ == Kind::Bytes; }
    bool is_list() const { return kind_ == Kind::List; }
    bool is_tuple() const { return kind_ == Kind::Tuple; }
    bool is_dict() const { return kind_ == Kind::Dict; }
    bool is_tensor() const { return kind_ == Kind::Tensor; }
    bool is_global() const { return kind_ == Kind::Global; }
    bool is_sequence() const { return kind_ == Kind::List || kind_ == Kind::Tuple; }

    bool as_bool() const { check(Kind::Bool, "bool"); return bool_; }
    int64_t as_int() const;
    double as_double() const;
    const std::string& as_string() const { check(Kind::String, "string"); return str_; }
    const std::string& as_path() const { check(Kind::Path, "path"); return str_; }
    const std::string& as_bytes() const { check(Kind::Bytes, "bytes"); return str_; }
    const std::string& global_module() const { check(Kind::Global, "global"); return module_; }
    const std::string& global_name() const { check(Kind::Global, "global"); return name_; }
    const torch::Tensor& as_tensor() const { check(Kind::Tensor, "tensor"); return tensor_; }
    const std::vector<Value>& as_sequence() const;
    std::vector<Value>& as_sequence_mut();
    const std::vector<std::pair<Value, Value>>& as_dict() const;
    std::vector<std::pair<Value, Value>>& as_dict_mut();

    /// 容器操作（仅 List 的 append 与 Dict 的 set 在 unpickler 中使用）。
    void append(Value item);
    void set(Value key, Value item);
    const Value* find(std::string_view key) const;

    std::string debug(int depth = 0) const;

 private:
    void check(Kind expected, const char* what) const;

    Kind kind_ = Kind::Null;
    bool bool_ = false;
    int64_t int_ = 0;
    double double_ = 0.0;
    std::string str_;
    std::string module_;
    std::string name_;
    torch::Tensor tensor_;
    std::shared_ptr<std::vector<Value>> list_;
    std::shared_ptr<std::vector<std::pair<Value, Value>>> dict_;
};

}  // namespace rvc::io
