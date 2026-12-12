module;
#include <ctranslate2/models/whisper.h>
#include "backend/inference/backends/ctranslate2/loaded_model.h"

module voc.models.whisper.ctranslate2.native;
import std;
import voc.inference.backends.ctranslate2;

extern "C++" {
namespace voc::whisper::ct2 {
namespace {

namespace engine = ctranslate2;

struct Session {
    explicit Session(const std::vector<std::shared_ptr<const engine::models::Model>>& models)
        : whisper(models, engine::ReplicaPoolConfig{.num_threads_per_replica = 4}),
          weights(std::static_pointer_cast<const engine::models::WhisperModel>(models.front())) {}

    engine::models::Whisper whisper;
    std::shared_ptr<const engine::models::WhisperModel> weights;
};

Decoded decode(Session& session, std::span<const float> mel, const std::string& language, bool defer_chinese) {
    auto& model = session.whisper;
    const auto bins = static_cast<engine::dim_t>(model.n_mels());
    if (mel.size() != static_cast<std::size_t>(bins) * segment_frames) {
        throw std::invalid_argument("Whisper Mel 特征尺寸不匹配");
    }
    const engine::StorageView features({1, bins, segment_frames}, const_cast<float*>(mel.data()));
    auto encoded = model.encode(features, false).get();
    std::string code = language;
    auto prompt = transcription_prompt(code, model.is_multilingual(), defer_chinese, [&] {
        const auto candidates = model.detect_language(encoded).front().get();
        if (candidates.empty()) throw std::runtime_error("Whisper language detection returned no candidates");
        return candidates.front().first;
    }, [&](const std::string& token) {
        return session.weights->get_vocabulary().contains(token);
    });
    if (prompt.empty()) return {{}, std::move(code)};
    engine::models::WhisperOptions options;
    options.beam_size = transcription_beam_size;
    auto result = model.generate(encoded, std::vector<std::vector<std::string>>{std::move(prompt)}, options).front().get();
    return {result.sequences.empty() ? std::string{} : decode_bytes(result.sequences.front()), std::move(code)};
}

} // namespace

Decoder open_native(const std::filesystem::path& folder, const std::string& device, const std::string& precision) {
    const auto loaded = voc::ct2_backend::load_model(folder, device, precision);
    const auto& models = loaded->replicas;
    auto session = std::make_shared<Session>(models);
    return {
        .mel_bins = static_cast<int>(session->whisper.n_mels()),
        .device = engine::device_to_str(models.front()->device()),
        .precision = engine::compute_type_to_str(models.front()->effective_compute_type()),
        .multilingual = session->whisper.is_multilingual(),
        .can_defer = true,
        .forward = [session = std::move(session)](std::span<const float> mel, const std::string& lang, bool defer) {
            return decode(*session, mel, lang, defer);
        },
    };
}

} // namespace voc::whisper::ct2
} // extern "C++"
