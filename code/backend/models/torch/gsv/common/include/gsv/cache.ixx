export module gsv.cache;
import std;
import gsv;
import voc.foundation.file_identity;

export namespace gsv {
struct ModelKey {
    std::string directory, frontend;
    bool cuda;
    int device;
    Fp16Mode precision;
    std::vector<voc::FileIdentity> package, gpt;
    voc::FileIdentity sovits, base;

    bool operator==(const ModelKey&) const = default;
};

inline ModelKey model_key(const Request& request, const WeightSources& weights) {
    return {request.models_dir, request.data_dir, request.use_cuda, request.device_index, request.fp16,
            voc::model_files(request.models_dir), voc::model_files(weights.gpt),
            voc::file_identity(weights.sovits), voc::file_identity(weights.sovits_base)};
}

struct ReferenceKey {
    voc::FileIdentity audio;
    std::string language, text;
    bool operator==(const ReferenceKey&) const = default;
};

inline ReferenceKey reference_key(const Request& request) {
    return {voc::file_identity(request.ref_wav), request.ref_lang, request.ref_text};
}
}
