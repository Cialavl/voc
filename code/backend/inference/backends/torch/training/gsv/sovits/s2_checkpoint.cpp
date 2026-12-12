module;

#include <torch/torch.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>

#include <ATen/Context.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/library.h>

module gsv.training.sovits;
import std;
import gsv.training.api;
import gsv.training.api_types;

extern "C++" {
namespace gsv::train {
namespace {

using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;
using torch::jit::Module;

class RngRestore {
public:
    explicit RngRestore(const c10::Device& device)
        : cpu_(at::globalContext().defaultGenerator(at::kCPU)), cpu_state_(cpu_.get_state()) {
        if (!device.is_cpu()) {
            accelerator_ = at::globalContext().defaultGenerator(device);
            accelerator_state_ = accelerator_.get_state();
        }
    }

    void save(AutogradContext* context) const {
        context->saved_data["cpu_rng"] = cpu_state_;
        if (accelerator_.defined()) context->saved_data["device_rng"] = accelerator_state_;
    }

    void replay(AutogradContext* context) {
        replayed_ = true;
        cpu_.set_state(context->saved_data.at("cpu_rng").toTensor());
        if (accelerator_.defined()) accelerator_.set_state(context->saved_data.at("device_rng").toTensor());
    }

    ~RngRestore() {
        if (!replayed_) return;
        cpu_.set_state(cpu_state_);
        if (accelerator_.defined()) accelerator_.set_state(accelerator_state_);
    }

private:
    at::Generator cpu_, accelerator_;
    Tensor cpu_state_, accelerator_state_;
    bool replayed_ = false;
};

Tensor run_block(const c10::IValue& block, at::TensorList tensors) {
    return Module(block.toObject()).forward({tensors[0], tensors[1], tensors[2], tensors[3]}).toTensor();
}

class BlockCheckpoint : public torch::autograd::Function<BlockCheckpoint> {
public:
    static Tensor forward(AutogradContext* context, const c10::IValue& block, at::TensorList tensors) {
        context->saved_data["block"] = block;
        context->saved_data["cuda_amp"] =
            tensors[0].is_cuda() && at::autocast::is_autocast_enabled(at::kCUDA);
        context->save_for_backward(tensors.vec());
        const RngRestore rng(tensors[0].device());
        rng.save(context);
        return run_block(block, tensors);
    }

    static variable_list backward(AutogradContext* context, variable_list gradients) {
        auto tensors = context->get_saved_variables();
        RngRestore rng(tensors[0].device());
        rng.replay(context);
        const at::AutoGradMode grad_mode(true);

        variable_list differentiable;
        std::vector<std::size_t> slots;
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i].requires_grad()) continue;
            // Recompute the block with the original effective weights as differentiation
            // targets and disconnected activation inputs. The outer graph propagates both VJPs.
            if (i < 4) tensors[i] = tensors[i].detach().requires_grad_(true);
            differentiable.push_back(tensors[i]);
            slots.push_back(i + 1);  // The module IValue has no gradient.
        }
        const auto output = [&] {
            // Recomputation must see the same input/weight casts as the original forward.
            const ScopedAmpAutocast autocast(context->saved_data.at("cuda_amp").toBool());
            return run_block(context->saved_data.at("block"), tensors);
        }();
        auto computed = torch::autograd::grad({output}, differentiable, gradients, false, false, true);
        variable_list result(tensors.size() + 1);
        for (std::size_t i = 0; i < slots.size(); ++i) result[slots[i]] = std::move(computed[i]);
        return result;
    }
};

Tensor checkpoint_block(const c10::IValue& block, const Tensor& x, const Tensor& time,
                        const Tensor& mask, const Tensor& frequencies) {
    variable_list tensors{x, time, mask, frequencies};
    if (!at::GradMode::is_enabled()) return run_block(block, tensors);
    for (const auto& parameter : Module(block.toObject()).parameters()) {
        if (parameter.requires_grad()) tensors.push_back(parameter);
    }
    return BlockCheckpoint::apply(block, at::TensorList(tensors));
}

TORCH_LIBRARY_FRAGMENT(gsv, library) {
    library.def("s2_checkpoint_block(Any block, Tensor x, Tensor time, Tensor mask, Tensor frequencies) -> Tensor");
}

TORCH_LIBRARY_IMPL(gsv, CompositeImplicitAutograd, library) {
    library.impl("s2_checkpoint_block", &checkpoint_block);
}

const auto checkpoint_symbol = c10::Symbol::fromQualString("gsv::s2_checkpoint_block");

Module estimator_of(Module& model) {
    return model.attr("cfm").toModule().attr("estimator").toModule();
}

void replace_call(torch::jit::Node* node, torch::jit::Node* call) {
    call->copyMetadata(node);
    call->output()->setType(node->output()->type());
    call->insertBefore(node);
    node->replaceAllUsesWith(call);
    node->destroy();
}

}

std::size_t enable_s2_checkpointing(Module& model) {
    auto estimator = estimator_of(model);
    auto graph = estimator.get_method("forward").graph();
    std::size_t count = 0;
    for (auto it = graph->nodes().begin(); it != graph->nodes().end();) {
        auto* node = *it++;
        if (node->kind() != torch::jit::prim::CallMethod || node->inputs().size() != 5 ||
            node->s(torch::jit::attr::name) != "forward") continue;
        const auto* block = node->input(0)->node();
        if (block->kind() != torch::jit::prim::GetAttr) continue;
        const auto* container = block->input(0)->node();
        if (container->kind() != torch::jit::prim::GetAttr ||
            container->s(torch::jit::attr::name) != "transformer_blocks") continue;
        replace_call(node, graph->create(checkpoint_symbol, node->inputs(), 1));
        ++count;
    }
    if (count == 0 || count != estimator.attr("transformer_blocks").toModule().children().size()) {
        throw std::runtime_error("S2 training graph does not expose all DiT blocks for gradient checkpointing");
    }
    return count;
}

void disable_s2_checkpointing(Module& model) {
    auto graph = estimator_of(model).get_method("forward").graph();
    for (auto it = graph->nodes().begin(); it != graph->nodes().end();) {
        auto* node = *it++;
        if (node->kind() != checkpoint_symbol) continue;
        auto* call = graph->create(torch::jit::prim::CallMethod, node->inputs(), 1);
        call->s_(torch::jit::attr::name, "forward");
        replace_call(node, call);
    }
}

}
} // extern "C++"
