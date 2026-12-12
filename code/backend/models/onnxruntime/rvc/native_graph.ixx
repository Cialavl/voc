module;
#include <torch/types.h>
#include "net_graph.pb.h"

export module rvc.models.dml.native_graph;
import std;
export import rvc.models.detail.netg;

export extern "C++" {

namespace rvc::models::dml {
class NetGraph {
public:
    explicit NetGraph(const char* name = "rvc_vocoder") {
        model_.set_ir_version(8);
        model_.set_producer_name("rvc");
        model_.add_opset_import()->set_version(17);
        graph_ = model_.mutable_graph();
        graph_->set_name(name);
    }

    void input(const char* name, std::int64_t channels, const char* time) {
        describe(graph_->add_input(), name, channels, time);
    }

    std::string weight(std::string name, const torch::Tensor& tensor) {
        const bool integer = tensor.scalar_type() == torch::kInt64;
        auto data = tensor.detach().to(torch::kCPU, integer ? torch::kInt64 : torch::kFloat32).contiguous();
        auto* param = graph_->add_initializer();
        param->set_name(name);
        param->set_data_type(integer ? 7 : 1);
        for (auto dimension : data.sizes()) param->add_dims(dimension);
        param->set_raw_data(data.data_ptr(), data.nbytes());
        return name;
    }

    native_onnx::Node& add(std::string op, std::string name, std::vector<std::string> inputs) {
        auto* node = graph_->add_node();
        node->set_op_type(std::move(op));
        node->set_name(name);
        node->add_output(std::move(name));
        for (auto& value : inputs) node->add_input(std::move(value));
        return *node;
    }

    std::string conv(std::string name, const std::string& input, const detail::netg::Conv1dParams& p) {
        return convolution("Conv", name, input, p.weight, p.bias, p.padding, p.stride, p.dilation, p.groups);
    }
    std::string up(std::string name, const std::string& input, const detail::netg::ConvTranspose1dParams& p) {
        return convolution("ConvTranspose", name, input, p.weight, p.bias, p.padding, p.stride, 1, 1);
    }
    std::string activation(const std::string& input, float slope) {
        auto& node = add("LeakyRelu", input + ".activation", {input});
        auto* alpha = node.add_attribute();
        alpha->set_name("alpha");
        alpha->set_type(1);
        alpha->set_f(slope);
        return node.output(0);
    }
    std::string finish(const std::string& signal) {
        add("Tanh", "audio", {signal});
        describe(graph_->add_output(), "audio", 1, "samples");
        return model_.SerializeAsString();
    }
    std::string output(const std::string& name, std::int64_t channels) {
        describe(graph_->add_output(), name.c_str(), channels, "frames");
        return model_.SerializeAsString();
    }
    void shaped_input(const std::string& name, int dtype, std::initializer_list<std::int64_t> dimensions) {
        shape_value(graph_->add_input(), name, dtype, dimensions);
    }
    std::string shaped_output(const std::string& name, std::initializer_list<std::int64_t> dimensions, int dtype = 1) {
        shape_value(graph_->add_output(), name, dtype, dimensions);
        return model_.SerializeAsString();
    }
    static void shape_value(native_onnx::ValueInfo* info, const std::string& name, int dtype,
                            std::initializer_list<std::int64_t> dimensions) {
        info->set_name(name);
        auto* type = info->mutable_type()->mutable_tensor_type();
        type->set_elem_type(dtype);
        auto* shape = type->mutable_shape();
        for (auto size : dimensions) {
            auto* dim = shape->add_dim();
            if (size >= 0) dim->set_dim_value(size);
        }
    }
    std::string ints(std::initializer_list<std::int64_t> values) {
        return weight("indices_" + std::to_string(graph_->initializer_size()),
                      torch::tensor(std::vector<std::int64_t>(values), torch::kInt64));
    }
    std::string op(const char* kind, std::vector<std::string> values) {
        return add(kind, "node_" + std::to_string(graph_->node_size()), std::move(values)).output(0);
    }
    std::string axis_op(const char* kind, std::vector<std::string> inputs, std::int64_t axis) {
        auto& node = add(kind, "node_" + std::to_string(graph_->node_size()), std::move(inputs));
        auto* attr = node.add_attribute();
        attr->set_name("axis"); attr->set_type(2); attr->set_i(axis);
        return node.output(0);
    }
    std::string transpose(const std::string& input, std::initializer_list<std::int64_t> perm) {
        auto& node = add("Transpose", "node_" + std::to_string(graph_->node_size()), {input});
        auto* attr = node.add_attribute();
        attr->set_name("perm"); attr->set_type(7);
        for (auto d : perm) attr->add_ints(d);
        return node.output(0);
    }
    std::string channels(const std::string& x, std::int64_t first, std::int64_t end) {
        return op("Slice", {x, ints({first}), ints({end}), ints({1})});
    }
private:
    static void describe(native_onnx::ValueInfo* info, const char* name, std::int64_t channels,
                         const char* time) {
        info->set_name(name);
        auto* tensor = info->mutable_type()->mutable_tensor_type();
        tensor->set_elem_type(1);
        auto* shape = tensor->mutable_shape();
        shape->add_dim()->set_dim_value(1);
        shape->add_dim()->set_dim_value(channels);
        if (time) shape->add_dim()->set_dim_param(time);
        else shape->add_dim()->set_dim_value(1);
    }
    std::string convolution(const char* op, const std::string& name, const std::string& x,
                            const torch::Tensor& w, const torch::Tensor& b, std::int64_t pad,
                            std::int64_t stride, std::int64_t dilation, std::int64_t groups) {
        std::vector<std::string> inputs{x, weight(name + ".weight", w)};
        if (b.defined()) inputs.push_back(weight(name + ".bias", b));
        auto& node = add(op, name, std::move(inputs));
        auto ints = [&](const char* key, std::initializer_list<std::int64_t> values) {
            auto* attr = node.add_attribute();
            attr->set_name(key);
            attr->set_type(7);
            for (auto v : values) attr->add_ints(v);
        };
        ints("pads", {pad, pad});
        ints("strides", {stride});
        ints("dilations", {dilation});
        auto* attr = node.add_attribute();
        attr->set_name("group");
        attr->set_type(2);
        attr->set_i(groups);
        return name;
    }
    native_onnx::Model model_;
    native_onnx::Graph* graph_;
};
} // namespace rvc::models::dml

}
