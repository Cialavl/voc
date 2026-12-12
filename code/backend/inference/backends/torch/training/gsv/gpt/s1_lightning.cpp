module;
#include <torch/torch.h>
#include <torch/script.h>

module gsv.training.gpt.optimizer;
import std;
import gsv.training.api_types;
import rvc.io;

extern "C++" {
namespace gsv::train {
namespace {
using rvc::io::Value;
const Value& field(const Value& obj, std::string_view key) {
    const auto* value = obj.find(key);
    if (!value) throw std::runtime_error("Lightning S1 checkpoint is missing " + std::string(key));
    return *value;
}
double number(const Value& value) {
    return value.is_tensor() ? value.as_tensor().item<double>() : value.as_double();
}
}

LightningS1Checkpoint read_lightning_s1(const std::filesystem::path& path,
    const torch::jit::Module& graph, const std::vector<TrainableParameter>& trainables) {
    const auto data = rvc::io::load_checkpoint_value(path);
    if (!data) throw std::runtime_error(data.error());
    field(*data,"pytorch-lightning_version");
    LightningS1Checkpoint result;
    result.epochs = field(*data,"epoch").as_int()+1;
    const auto attempted_updates = field(*data,"global_step").as_int();
    const auto& fit = field(field(*data,"loops"),"fit_loop");
    result.batches = field(field(field(fit,"epoch_loop.batch_progress"),"total"),"completed").as_int();
    const auto& optimizers = field(*data,"optimizer_states").as_sequence();
    const auto& schedules = field(*data,"lr_schedulers").as_sequence();
    if (optimizers.size()!=1 || schedules.size()!=1) throw std::runtime_error("V5 S1 requires one optimizer and scheduler");
    result.scheduler_steps = field(schedules.front(),"_current_step").as_int();
    const auto& groups = field(optimizers.front(),"param_groups").as_sequence();
    if (groups.size()!=1) throw std::runtime_error("Unexpected Lightning S1 optimizer parameter groups");
    const auto& ids = field(groups.front(),"params").as_sequence();
    result.lr = number(field(groups.front(),"lr"));
    for (const auto* key : {"MixedPrecision","native_amp_scaling_state"}) {
        if (const auto* scaler = data->find(key); scaler && scaler->is_dict() && scaler->find("scale")) {
            result.scaled = true;
            result.grad_scale = number(field(*scaler,"scale"));
            result.growth_tracker = field(*scaler,"_growth_tracker").as_int();
        }
    }

    // torch.optim serializes IDs by parameter registration order. ScaledAdam
    // keeps a single stacked state at the first ID of each (dtype,shape) group.
    std::set<std::string> names;
    for (const auto& named : graph.named_parameters()) names.insert(named.name);
    using Shape = std::pair<at::ScalarType,std::vector<int64_t>>;
    std::map<Shape,std::vector<std::string>> batches;
    std::unordered_map<std::string,std::int64_t> id_by_name;
    for (const auto& [key,value] : field(*data,"state_dict").as_dict()) {
        if (!key.is_string() || !names.contains(key.as_string())) continue;
        const auto& tensor = value.as_tensor();
        if (id_by_name.size() >= ids.size()) throw std::runtime_error("Incomplete S1 optimizer parameter list");
        id_by_name.emplace(key.as_string(),ids[id_by_name.size()].as_int());
        result.model.emplace(key.as_string(),tensor);
        batches[{tensor.scalar_type(),tensor.sizes().vec()}].push_back(key.as_string());
    }
    if (id_by_name.size()!=ids.size() || names.size()!=result.model.size())
        throw std::runtime_error("Lightning S1 parameter names do not match the V5 training graph");
    const auto& dictionary = field(optimizers.front(),"state");
    std::map<int64_t,const Value*> states;
    for (const auto& [id,state] : dictionary.as_dict()) states.emplace(id.as_int(),&state);
    // Lightning counts calls to optimizer.step(), including updates GradScaler
    // skipped. ScaledAdam itself records only the updates it actually applied.
    if (!states.empty()) result.updates = field(*states.begin()->second,"step").as_int();
    if (result.updates < 0 || result.updates > attempted_updates)
        throw std::runtime_error("Invalid Lightning optimizer step count");
    std::unordered_map<std::string,ScaledAdamParameterState> individual;
    for (const auto& [shape,members] : batches) {
        const auto found = states.find(id_by_name.at(members.front()));
        if (found==states.end()) {
            if (result.updates) throw std::runtime_error("Missing S1 optimizer state for " + members.front());
            continue;
        }
        const auto& state = *found->second;
        if (const auto* norms=state.find("model_norms")) result.optimizer.model_norms = norms->as_tensor();
        if (const auto* limit=state.find("model_norm_threshold")) result.optimizer.model_norm_threshold = number(*limit);
        if (const auto* count=state.find("num_clipped")) result.optimizer.num_clipped = count->as_int();
        for (std::size_t row=0; row<members.size(); ++row) {
            auto& entry = individual[members[row]];
            entry.initialized = true;
            entry.step = field(state,"step").as_int();
            entry.delta = field(state,"delta").as_tensor().select(0,row);
            entry.exp_avg_sq = field(state,"exp_avg_sq").as_tensor().select(0,row);
            if (const auto* rms = state.find("param_rms")) {
                entry.param_rms = rms->as_tensor().select(0,row).reshape({});
                entry.scale_exp_avg_sq = field(state,"scale_exp_avg_sq").as_tensor().select(0,row).reshape({});
                entry.scale_grads = field(state,"scale_grads").as_tensor().select(1,row).reshape({-1});
            }
            if (entry.step != result.updates) throw std::runtime_error("Inconsistent Lightning optimizer step");
        }
    }
    result.optimizer.group_step = result.updates;
    for (const auto& parameter : trainables) {
        result.optimizer.parameters.push_back(result.updates ? individual.at(parameter.name) : ScaledAdamParameterState{});
    }
    return result;
}
}
} // extern "C++"
