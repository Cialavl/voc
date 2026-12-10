#pragma once
#include "rvc/models/roformer.hpp"
#include <cstdint>
#include <torch/serialize.h>

namespace rvc::models::pymss_wire {
enum class Tag : std::int64_t { settings = 1, model, waveform, progress, stem, finished, error };
struct Message {
    Tag tag;
    std::int64_t size;
};
static_assert(sizeof(Message) == 16);
inline constexpr std::int64_t version = 1;

inline c10::IValue settings(const RoformerOptions &o, bool legacy) {
    c10::impl::GenericDict d(c10::StringType::get(), c10::AnyType::get());
    d.insert("version", version);
    d.insert("legacy", legacy);
    d.insert("pymss_config", o.pymss_config);
    d.insert("shifts", o.legacy.shifts);
    d.insert("split", o.legacy.split);
    d.insert("demix_overlap", o.legacy.overlap);
    d.insert("overlap", o.overlap_samples);
    d.insert("batch", o.batch_size);
    d.insert("tta", o.tta);
    d.insert("normalize", o.normalize_outputs);
    c10::List<int64_t> ids;
    for (auto id : o.cuda_device_ids)
        ids.push_back(id);
    d.insert("devices", ids);
    if (o.chunk_samples)
        d.insert("chunk", *o.chunk_samples);
    if (o.standardize)
        d.insert("standardize", *o.standardize);
    if (o.stem_batch_size)
        d.insert("stem_batch", *o.stem_batch_size);
    if (o.mask_mode)
        d.insert("mask", *o.mask_mode);
    if (o.cuda_attention_backend)
        d.insert("attention", *o.cuda_attention_backend);
    if (o.model_dtype)
        d.insert("dtype", *o.model_dtype);
    return d;
}
inline RoformerOptions options(const c10::IValue &value) {
    const auto d = value.toGenericDict();
    if (d.at("version").toInt() != version)
        throw std::runtime_error("Incompatible PyMSS runtime");
    RoformerOptions o;
    o.pymss_config = d.contains("pymss_config") ? d.at("pymss_config").toBool() :
        (!d.contains("legacy") || !d.at("legacy").toBool());
    if (d.contains("shifts")) {
        o.legacy.shifts = static_cast<int>(d.at("shifts").toInt());
        o.legacy.split = d.at("split").toBool();
        o.legacy.overlap = d.at("demix_overlap").toDouble();
    }
    o.overlap_samples = d.at("overlap").toInt();
    o.batch_size = d.at("batch").toInt();
    o.tta = d.at("tta").toBool();
    o.normalize_outputs = d.at("normalize").toBool();
    for (const auto& id : d.at("devices").toListRef())
        o.cuda_device_ids.push_back(static_cast<int>(id.toInt()));
    if (d.contains("chunk"))
        o.chunk_samples = d.at("chunk").toInt();
    if (d.contains("standardize"))
        o.standardize = d.at("standardize").toBool();
    if (d.contains("stem_batch"))
        o.stem_batch_size = d.at("stem_batch").toInt();
    if (d.contains("mask"))
        o.mask_mode = d.at("mask").toStringRef();
    if (d.contains("attention"))
        o.cuda_attention_backend = d.at("attention").toStringRef();
    if (d.contains("dtype"))
        o.model_dtype = d.at("dtype").toStringRef();
    return o;
}
} // namespace rvc::models::pymss_wire
