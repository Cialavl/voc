#pragma once

// 服务实现内部适配层：纯项目合成契约 <-> 模型 gsv API。
// 仅由 inference/service/inference/gsv 下的实现 TU 在 import std/gsv/纯契约模块后包含；
// 不进入任何公共模块接口，也不被工作流包含。

namespace voc::inference::detail {

inline ::gsv::CacheDitOptions to_model(const ::voc::compute::gsv::CacheDitOptions& source) {
    ::gsv::CacheDitOptions target;
    target.mode = source.mode;
    target.front_blocks = source.front_blocks;
    target.threshold = source.threshold;
    target.warmup = source.warmup;
    target.downsample = source.downsample;
    target.warmup_interval = source.warmup_interval;
    target.max_cached = source.max_cached;
    target.max_continuous = source.max_continuous;
    target.max_accumulated = source.max_accumulated;
    target.ignore_prompt = source.ignore_prompt;
    target.force = source.force;
    target.trace = source.trace;
    target.static_conditioning = source.static_conditioning;
    return target;
}

inline ::gsv::Request to_model(const ::voc::compute::gsv::Request& source) {
    ::gsv::Request target;
    target.models_dir = source.models_dir;
    target.data_dir = source.data_dir;
    target.ref_wav = source.ref_wav;
    target.ref_text = source.ref_text;
    target.text = source.text;
    target.ref_lang = source.ref_lang;
    target.text_lang = source.text_lang;
    target.split_method = source.split_method;
    target.top_k = source.top_k;
    target.top_p = source.top_p;
    target.temperature = source.temperature;
    target.repetition_penalty = source.repetition_penalty;
    target.speed = source.speed;
    target.fragment_interval = source.fragment_interval;
    target.seed = source.seed;
    target.sample_steps = source.sample_steps;
    target.cfg_rate = source.cfg_rate;
    target.batch_size = source.batch_size;
    target.batch_threshold = source.batch_threshold;
    target.split_bucket = source.split_bucket;
    target.use_cuda = source.use_cuda;
    switch (source.fp16) {
    case ::voc::compute::gsv::Fp16Mode::On: target.fp16 = ::gsv::Fp16Mode::On; break;
    case ::voc::compute::gsv::Fp16Mode::Off: target.fp16 = ::gsv::Fp16Mode::Off; break;
    default: target.fp16 = ::gsv::Fp16Mode::Auto; break;
    }
    target.out_wav = source.out_wav;
    target.cache_dit = to_model(source.cache_dit);
    target.use_flash_attention = source.use_flash_attention;
    target.use_cuda_graph = source.use_cuda_graph;
    target.device_index = source.device_index;
    target.automatic_device = source.automatic_device;
    return target;
}

inline ::gsv::WeightSources to_model(const ::voc::compute::gsv::WeightSources& source) {
    return {source.gpt, source.sovits, source.sovits_base};
}

inline ::voc::compute::gsv::Stage to_contract(::gsv::Stage stage) {
    using Contract = ::voc::compute::gsv::Stage;
    switch (stage) {
    case ::gsv::Stage::Idle: return Contract::Idle;
    case ::gsv::Stage::Loading: return Contract::Loading;
    case ::gsv::Stage::PreparingReference: return Contract::PreparingReference;
    case ::gsv::Stage::Synthesizing: return Contract::Synthesizing;
    case ::gsv::Stage::Saving: return Contract::Saving;
    case ::gsv::Stage::Done: return Contract::Done;
    case ::gsv::Stage::Failed: return Contract::Failed;
    case ::gsv::Stage::Cancelled: return Contract::Cancelled;
    }
    return Contract::Idle;
}

inline ::voc::compute::gsv::Level to_contract(::gsv::Level level) {
    using Contract = ::voc::compute::gsv::Level;
    switch (level) {
    case ::gsv::Level::Info: return Contract::Info;
    case ::gsv::Level::Stage: return Contract::Stage;
    case ::gsv::Level::Warning: return Contract::Warning;
    case ::gsv::Level::Error: return Contract::Error;
    case ::gsv::Level::Success: return Contract::Success;
    }
    return Contract::Info;
}

inline ::voc::compute::gsv::Event::Kind to_contract(::gsv::Event::Kind kind) {
    using Contract = ::voc::compute::gsv::Event::Kind;
    switch (kind) {
    case ::gsv::Event::Kind::Log: return Contract::Log;
    case ::gsv::Event::Kind::Stage: return Contract::Stage;
    case ::gsv::Event::Kind::Plan: return Contract::Plan;
    case ::gsv::Event::Kind::Chunk: return Contract::Chunk;
    case ::gsv::Event::Kind::Audio: return Contract::Audio;
    case ::gsv::Event::Kind::Saved: return Contract::Saved;
    case ::gsv::Event::Kind::Finished: return Contract::Finished;
    }
    return Contract::Log;
}

inline ::voc::compute::gsv::Event to_contract(::gsv::Event source) {
    ::voc::compute::gsv::Event target;
    target.kind = to_contract(source.kind);
    target.level = to_contract(source.level);
    target.stage = to_contract(source.stage);
    target.text = std::move(source.text);
    target.chunk_index = source.chunk_index;
    target.chunk_count = source.chunk_count;
    target.seconds = source.seconds;
    target.ok = source.ok;
    target.cancelled = source.cancelled;
    target.samples = std::move(source.samples);
    target.sample_rate = source.sample_rate;
    target.last = source.last;
    return target;
}

inline ::voc::compute::gsv::Result to_contract(const ::gsv::Result& source) {
    auto target =
        ::voc::compute::gsv::Result{source.ok, source.cancelled, source.error, source.out_wav, source.seconds,
                                    source.recovery_audio};
    // R14：CPU 会话的实际执行设备就是 CPU；GPU 路径由 synthesis_session 填实际 cuda:N。
    target.device = "cpu";
    return target;
}

} // namespace voc::inference::detail
