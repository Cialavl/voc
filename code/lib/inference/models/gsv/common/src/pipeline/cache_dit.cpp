#include "pipeline/cache_dit.hpp"

#include "core/log.hpp"

#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/csrc/jit/passes/dead_code_elimination.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gsv::pipeline {
namespace {

using torch::Tensor;
using torch::jit::Graph;
using torch::jit::Module;
using torch::jit::Node;
using torch::jit::Value;

constexpr auto kCall = torch::jit::prim::CallMethod;
constexpr auto kAttr = torch::jit::prim::GetAttr;
constexpr auto kName = torch::jit::attr::name;

std::string attribute(const Value* value) {
    const auto* node = value->node();
    return node->kind() == kAttr ? node->s(kName) : std::string{};
}

Module child(const Module& module, const std::string& name) {
    return Module(module.attr(name).toObject());
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(std::string("CFM: ") + message);
}

struct EstimatorPlan {
    torch::jit::GraphExecutor trunk;
    torch::jit::GraphExecutor static_inputs;
    std::vector<torch::jit::Method> blocks;
    std::optional<torch::jit::Method> norm;
    std::optional<torch::jit::Method> project;
    bool initial = false;
};

EstimatorPlan split_estimator(Module& estimator, const std::string& name, bool initial) {
    EstimatorPlan plan;
    plan.initial = initial;
    const auto graph = estimator.get_method(name).graph();
    require(graph->inputs().size() == (initial ? 6 : 7) && graph->outputs().size() == 1,
            "unsupported V5 estimator inputs");
    const auto container = child(estimator, "transformer_blocks");
    const Node* first = nullptr;
    const Node* last = nullptr;
    const Node* norm = nullptr;
    const Node* project = nullptr;
    for (const auto* node : graph->nodes()) {
        if (node->kind() != kCall) continue;
        const auto* receiver = node->input(0)->node();
        if (receiver->kind() != kAttr) continue;
        const auto tag = receiver->s(kName);
        if (attribute(receiver->input(0)) == "transformer_blocks") {
            require(node->inputs().size() == 5 && node->outputs().size() == 1 &&
                        tag == std::to_string(plan.blocks.size()),
                    "unsupported V5 DiT blocks");
            if (!first) first = node;
            if (last) {
                require(node->input(2) == last->output() && node->input(1) == first->input(1) &&
                        node->input(3) == first->input(3) && node->input(4) == first->input(4),
                        "V5 DiT blocks are not a sequential chain");
            }
            last = node;
            plan.blocks.push_back(child(container, tag).get_method(node->s(kName)));
        } else if (tag == "norm_out") {
            norm = node;
        } else if (tag == "proj_out") {
            project = node;
        }
    }
    require(first && last && norm && project && norm->inputs().size() == 3 &&
                norm->input(1) == first->input(1) && norm->input(2) == last->output() &&
                project->inputs().size() == 2 && project->input(1) == norm->output(),
            "unsupported V5 DiT output head");
    const auto* output = graph->outputs()[0];
    const Value* text_cache = nullptr;
    if (initial) {
        const auto* tuple = output->node();
        require(tuple->kind() == torch::jit::prim::TupleConstruct && tuple->inputs().size() == 2 &&
                    tuple->input(0) == project->output(), "unsupported initial V5 estimator output");
        text_cache = tuple->input(1);
    } else {
        require(output == project->output(), "unsupported V5 estimator output");
    }

    // Reuse the installed trace's exact embeddings, RoPE, mask and dtype/device logic.
    auto trunk = std::make_shared<Graph>();
    std::unordered_map<const Value*, Value*> mapped;
    for (const auto* value : graph->inputs()) mapped.emplace(value, trunk->addInput()->setType(value->type()));
    for (auto* node : graph->nodes()) {
        if (node == first) break;
        auto* clone = trunk->appendNode(trunk->createClone(node, [&](Value* value) { return mapped.at(value); }));
        for (std::size_t i = 0; i < node->outputs().size(); ++i) mapped.emplace(node->output(i), clone->output(i));
    }
    std::vector<Value*> result;
    for (std::size_t i = 1; i < first->inputs().size(); ++i) result.push_back(mapped.at(first->input(i)));
    if (text_cache) result.push_back(mapped.at(text_cache));
    if (initial) {
        // Only RoPE, the sequence mask and the encoded text are invariant.
        // Dead-code elimination removes the time and noisy-audio projections.
        auto* constants=trunk->appendNode(trunk->createTuple({result[2],result[3],result[4]}));
        trunk->registerOutput(constants->output());
        auto basis=trunk->copy();
        trunk->eraseOutput(0);
        constants->destroy();
        torch::jit::EliminateDeadCode(basis);
        plan.static_inputs=torch::jit::GraphExecutor(basis,"gsv_dit_static_inputs");
    }
    trunk->registerOutput(trunk->appendNode(trunk->createTuple(result))->output());
    plan.trunk = torch::jit::GraphExecutor(trunk, "gsv_dit_trunk");
    plan.norm.emplace(child(estimator, "norm_out").get_method(norm->s(kName)));
    plan.project.emplace(child(estimator, "proj_out").get_method(project->s(kName)));
    return plan;
}

struct Branch {
    Tensor front_reference;
    Tensor middle_residual;
    std::int64_t hits = 0;
    std::int64_t consecutive = 0;
    std::int64_t misses = 0;
    double accumulated = 0.0;
};

struct SamplingCache {
    const CacheDitOptions& options;
    std::int64_t front;
    std::int64_t stride;
    Tensor mask;
    std::array<Branch, 2> branches{};
};

struct StaticConditioning {
    Tensor audio_weight, condition, negative_condition;
    c10::IValue rope, mask;
    torch::jit::Method position, time_embed;

    StaticConditioning(const Module& estimator, EstimatorPlan& plan,const Tensor& x,const Tensor& prompt,
                       const Tensor& text,const Tensor& lengths,bool cfg)
        : position(child(child(estimator,"input_embed"),"conv_pos_embed").get_method("forward")),
          time_embed(child(estimator,"time_embed").get_method("forward")) {
        torch::jit::Stack stack{estimator._ivalue(),x,prompt,text,lengths,torch::zeros({x.size(0)},x.options())};
        plan.static_inputs.run(stack);
        const auto values=stack.back().toTuple();
        const auto& elements=values->elements();
        rope=elements[0];
        mask=elements[1];
        const auto encoded=elements[2].toTensor();
        const auto projection=child(child(estimator,"input_embed"),"proj");
        const auto weight=projection.attr("weight").toTensor();
        audio_weight=weight.slice(1,0,x.size(1));
        const auto fixed_weight=weight.slice(1,x.size(1));
        const auto bias=projection.attr("bias").toTensor();
        const auto cond=prompt.transpose(1,2);
        condition=at::linear(at::cat({cond,encoded},-1),fixed_weight,bias);
        if (cfg) negative_condition=at::linear(at::cat({at::zeros_like(cond),encoded},-1),fixed_weight,bias);
    }
    std::vector<c10::IValue> trunk(const Tensor& x,const Tensor& time,size_t branch) const {
        const auto projected=at::linear(x.transpose(1,2),audio_weight)+(branch==0 ? condition : negative_condition);
        const auto blocked=mask.toTensor().logical_not().unsqueeze(-1);
        const auto pos=position({projected.masked_fill(blocked,0)}).toTensor().masked_fill(blocked,0);
        return {time_embed({time}),projected+pos,rope,mask};
    }
};

Tensor execute_step(EstimatorPlan& plan, const Module& estimator, const Tensor& x, const Tensor& prompt,
                    const Tensor& text, const Tensor& lengths, const Tensor& time, Tensor& text_cache,
                    SamplingCache& cache, std::int64_t step, std::size_t index,const StaticConditioning* fixed) {
    std::vector<c10::IValue> args;
    if (fixed) args=fixed->trunk(x,time,index);
    else {
        torch::jit::Stack stack{estimator._ivalue(), x, prompt, text, lengths, time};
        if (!plan.initial) stack.emplace_back(text_cache);
        plan.trunk.run(stack);
        args=stack.back().toTuple()->elements().vec();
        if (plan.initial) text_cache = args[4].toTensor();
    }
    auto hidden = args[1].toTensor();
    const auto trunk = hidden;
    const auto run_blocks = [&](std::int64_t start, std::int64_t end) {
        for (auto i = start; i < end; ++i) {
            hidden = plan.blocks[i]({args[0], hidden, args[2], args[3]}).toTensor();
        }
    };
    if (cache.front==0) {
        run_blocks(0,static_cast<std::int64_t>(plan.blocks.size()));
        return (*plan.project)({(*plan.norm)({args[0],hidden})}).toTensor();
    }
    run_blocks(0, cache.front);
    const auto front = hidden;
    auto residual = front.to(torch::kFloat32) - trunk.to(torch::kFloat32);
    if (cache.stride > 1) residual = residual.slice(1, 0, residual.size(1), cache.stride);
    auto& branch = cache.branches[index];
    const auto& options = cache.options;
    const auto previous = branch.front_reference.defined() ? branch.front_reference : torch::zeros_like(residual);
    auto numerator = (residual - previous).abs();
    auto denominator = previous.abs();
    if (cache.mask.defined()) {
        numerator = numerator * cache.mask;
        denominator = denominator * cache.mask;
    }
    const double drift = (numerator.sum({1, 2}) / (denominator.sum({1, 2}) + 1e-6)).max().item<double>();
    const bool warmup = step < options.warmup && step % std::max<std::int64_t>(1, options.warmup_interval) == 0;
    const bool hit = branch.middle_residual.defined() && !warmup && drift < options.threshold &&
                     (options.max_cached < 0 || branch.hits < options.max_cached) &&
                     (options.max_continuous < 0 || branch.consecutive < options.max_continuous) &&
                     (options.max_accumulated <= 0.0 || branch.accumulated < options.max_accumulated);
    if (drift > 0.0) branch.accumulated += drift;
    if (hit) {
        hidden = front + branch.middle_residual;
        ++branch.hits;
        ++branch.consecutive;
    } else {
        run_blocks(cache.front, static_cast<std::int64_t>(plan.blocks.size()));
        branch.middle_residual = hidden - front;
        branch.front_reference = residual;
        branch.consecutive = 0;
        ++branch.misses;
    }
    if (options.trace) gsv::log::info("cache_dit: step={} branch={} fd={:.6g} {}", step, index, drift, hit ? "hit" : "miss");
    return (*plan.project)({(*plan.norm)({args[0], hidden})}).toTensor();
}

} // namespace

bool use_static_cfm_conditioning(const CacheDitOptions& options) {
    if (options.static_conditioning) return *options.static_conditioning;
    const char* flag=std::getenv("GSVV5_CFM_STATIC_CACHE");
    if (!flag) flag=std::getenv("GSVV4_CFM_STATIC_CACHE");
    return !flag || std::string_view(flag)!="0";
}

std::int64_t cache_dit_front_blocks(const CacheDitOptions& options, std::int64_t steps,
                                    std::string_view model_version) {
    std::string normalized = options.mode;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    auto mode = std::string_view(normalized);
    const auto first = mode.find_first_not_of(" \r\n\t");
    mode = first == std::string_view::npos ? std::string_view{} :
        mode.substr(first, mode.find_last_not_of(" \r\n\t") - first + 1);
    std::int64_t blocks = 0;
    if (options.front_blocks) blocks = *options.front_blocks;
    else if (mode == "auto") blocks = steps >= 16 ? 8 : 0;
    else if (mode == "on" || mode == "true" || mode == "yes") blocks = 8;
    else if (!mode.empty() && mode != "off" && mode != "none" && mode != "false" && mode != "no") {
        if (mode.starts_with('f')) mode.remove_prefix(1);
        const auto result = std::from_chars(mode.data(), mode.data() + mode.size(), blocks);
        if (mode.empty() || result.ec != std::errc{} || result.ptr != mode.data() + mode.size()) {
            throw std::invalid_argument("cache_dit must be off, auto, f4, f8, f16 or a block count");
        }
    }
    if (steps < 1 || (!options.force && (steps < 16 || model_version == "v5turbo"))) return 0;
    return std::max<std::int64_t>(0, blocks);
}

struct CachedCfm::Impl {
    Module estimator;
    std::vector<torch::jit::Method> methods;
    std::vector<EstimatorPlan> plans;
    std::size_t positive = 0;
    std::optional<std::size_t> negative;
    double temperature;

    Impl(Module& module, std::int64_t exported_steps, double exported_guidance, double temperature_)
        : estimator(child(child(module, "cfm"), "estimator")), temperature(temperature_) {
        std::vector<std::string> calls;
        for (const auto* node : module.get_method("forward").graph()->nodes()) {
            if (node->kind() == kCall && attribute(node->input(0)) == "estimator") calls.push_back(node->s(kName));
        }
        require(!calls.empty(), "model graph does not expose the V5 estimator");
        methods.push_back(estimator.get_method(calls[0]));
        const bool cfg = exported_guidance > 1e-5;
        if (exported_steps > 0 && calls.size() == static_cast<std::size_t>(exported_steps) * (cfg ? 2 : 1)) {
            if (exported_steps > 1) {
                positive = methods.size();
                methods.push_back(estimator.get_method(calls[cfg ? 2 : 1]));
            }
            if (cfg) {
                negative = methods.size();
                methods.push_back(estimator.get_method(calls[1]));
            }
        }
    }

    void prepare_cache() {
        if (!plans.empty()) return;
        std::vector<EstimatorPlan> prepared;
        for (std::size_t i = 0; i < methods.size(); ++i) {
            prepared.push_back(split_estimator(estimator, methods[i].name(), i == 0));
            require(prepared.back().blocks.size() == prepared.front().blocks.size(),
                    "V5 estimator branches have different depths");
        }
        plans = std::move(prepared);
    }
};

CachedCfm::CachedCfm(Module& module, std::int64_t steps, double guidance, double temperature)
    : impl_(std::make_unique<Impl>(module, steps, guidance, temperature)) {}
CachedCfm::~CachedCfm() = default;

Tensor CachedCfm::run(const Tensor& mu, const Tensor& lengths, const Tensor& prompt,
                      const Tensor& noise, const CacheDitOptions& options, std::int64_t front_blocks,
                      std::int64_t steps, double guidance) {
    const c10::InferenceMode inference;
    require(steps > 0 && std::isfinite(guidance) && guidance >= 0.0, "invalid sampling steps or CFG rate");
    const auto frames = noise.size(-1);
    const auto prefix = prompt.size(-1);
    const auto stride = std::max<std::int64_t>(1, options.downsample);
    const bool static_conditioning=use_static_cfm_conditioning(options);
    if (front_blocks > 0 || static_conditioning) {
        impl_->prepare_cache();
        front_blocks = std::min(front_blocks, static_cast<std::int64_t>(impl_->plans.front().blocks.size()) - 1);
    }
    SamplingCache cache{options, front_blocks, frames % stride == 0 ? stride : 1, {}};
    if (front_blocks > 0 && options.ignore_prompt) {
        const auto positions = torch::arange(0, frames, cache.stride, lengths.options()).unsqueeze(0);
        const auto mask = (positions >= prefix) & (positions < lengths.reshape({-1, 1}));
        if (mask.any().item<bool>()) cache.mask = mask.unsqueeze(-1).to(torch::kFloat32);
    }
    auto x = noise * impl_->temperature;
    auto condition = torch::zeros_like(x);
    condition.narrow(-1, 0, prefix).copy_(prompt);
    const bool use_cfg = guidance > 1e-5;
    // In V5 CFG drops the audio conditioning while preserving text. A positive-only
    // trace can evaluate the negative branch with a zero audio condition.
    const auto negative_condition = use_cfg && !impl_->negative ? torch::zeros_like(condition) : condition;
    x.narrow(-1, 0, prefix).zero_();
    const auto text = mu.transpose(2, 1);
    Tensor text_cache;
    std::optional<StaticConditioning> fixed;
    if (static_conditioning) fixed.emplace(impl_->estimator,impl_->plans.front(),x,condition,text,lengths,use_cfg);
    const double dt = 1.0 / static_cast<double>(steps);
    const auto estimate = [&](std::size_t method, const Tensor& audio_condition, const Tensor& time,
                              std::int64_t step, std::size_t branch) -> Tensor {
        if (front_blocks > 0 || fixed) {
            auto branch_text = text_cache;
            auto& shared_text = branch == 0 ? text_cache : branch_text;
            return execute_step(impl_->plans[method], impl_->estimator, x, audio_condition, text,
                                lengths, time, shared_text, cache, step, branch,fixed ? &*fixed : nullptr).transpose(2, 1);
        }
        std::vector<torch::jit::IValue> args{x, audio_condition, text, lengths, time};
        if (method != 0) {
            args.emplace_back(text_cache);
            return impl_->methods[method](std::move(args)).toTensor().transpose(2, 1);
        }
        const auto result = impl_->methods[method](std::move(args)).toTuple();
        if (branch == 0) text_cache = result->elements()[1].toTensor();
        return result->elements()[0].toTensor().transpose(2, 1);
    };
    for (std::int64_t step = 0; step < steps; ++step) {
        const auto t = torch::full({x.size(0)}, static_cast<double>(step) * dt, x.options());
        auto prediction = estimate(step == 0 ? 0 : impl_->positive, condition, t, step, 0);
        if (use_cfg) {
            const auto negative = estimate(impl_->negative.value_or(impl_->positive), negative_condition, t, step, 1);
            prediction = prediction + (prediction - negative) * guidance;
        }
        x = x + dt * prediction;
        x.narrow(-1, 0, prefix).zero_();
    }
    if (front_blocks > 0) {
        gsv::log::info("cache_dit: front={} positive={}/{} negative={}/{}", cache.front,
                       cache.branches[0].hits, cache.branches[0].hits + cache.branches[0].misses,
                       cache.branches[1].hits, cache.branches[1].hits + cache.branches[1].misses);
    }
    return x;
}

} // namespace gsv::pipeline
