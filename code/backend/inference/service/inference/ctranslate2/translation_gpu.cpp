module;
#include <windows.h>
#include <ctranslate2/translator.h>
#include "backend/inference/backends/ctranslate2/loaded_model.h"

module voc.inference.service.ctranslate2.translation_gpu;
import std;
import voc.inference.backends.ctranslate2;

extern "C++" {

struct VocCt2Translator {
    explicit VocCt2Translator(const voc::ct2_backend::LoadedModel& models)
        : translator(models.replicas), device_index(models.replicas.at(0)->device_index()),
          compute_type(ctranslate2::compute_type_to_str(models.replicas.at(0)->effective_compute_type())) {}

    ctranslate2::Translator translator;
    std::int32_t device_index;
    std::string compute_type;
};

namespace {

VocCt2Text view(std::string_view text) noexcept {
    return {text.data(), text.size()};
}

std::string utf8(VocCt2Text text) {
    if (text.size == 0) return {};
    if (!text.data || !std::in_range<int>(text.size) ||
        !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data, static_cast<int>(text.size), nullptr, 0))
        throw std::invalid_argument("Invalid UTF-8 input");
    return {text.data, text.size};
}

template<class Operation>
VocCt2Status invoke(char* error, std::size_t capacity, Operation&& operation) noexcept {
    const auto write_error = [error, capacity](std::string_view text) {
        if (!error || capacity == 0) return;
        const auto length = std::min(text.size(), capacity - 1);
        if (length) std::copy_n(text.data(), length, error);
        error[length] = '\0';
    };
    try {
        write_error({});
        operation();
        return VOC_CT2_OK;
    } catch (const std::invalid_argument& failure) {
        write_error(failure.what());
        return VOC_CT2_INVALID_INPUT;
    } catch (const std::exception& failure) {
        write_error(failure.what());
    } catch (...) {
        write_error("CTranslate2 execution failed");
    }
    return VOC_CT2_EXECUTION_FAILED;
}

struct TranslationBatch : VocCt2TranslationBatch {
    struct Row {
        std::vector<std::vector<VocCt2Text>> tokens;
        std::vector<VocCt2Hypothesis> hypotheses;
    };

    explicit TranslationBatch(std::vector<ctranslate2::TranslationResult> result)
        : result(std::move(result)), rows(this->result.size()) {
        entries.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& source = this->result[i];
            auto& row = rows[i];
            row.tokens.resize(source.hypotheses.size());
            row.hypotheses.reserve(row.tokens.size());
            for (std::size_t j = 0; j < row.tokens.size(); ++j) {
                auto& tokens = row.tokens[j];
                for (const auto& token : source.hypotheses[j]) tokens.push_back(view(token));
                row.hypotheses.push_back({{tokens.data(), tokens.size()}, source.scores.at(j)});
            }
            entries.push_back({row.hypotheses.data(), row.hypotheses.size()});
        }
        translations = entries.data();
        count = entries.size();
    }

    const std::vector<ctranslate2::TranslationResult> result;
    std::vector<Row> rows;
    std::vector<VocCt2Translation> entries;
};

extern "C" VocCt2Status create_translator(VocCt2Text folder, std::int32_t device_index, VocCt2Text precision,
                                          VocCt2Translator** out, char* error, std::size_t capacity) noexcept {
    if (out) *out = nullptr;
    return invoke(error, capacity, [&] {
        if (!out || device_index < 0) throw std::invalid_argument("Invalid translator output or CUDA device index");
        const auto path = utf8(folder);
        if (path.empty() || path.contains('\0')) throw std::invalid_argument("Invalid model directory");
        const auto type = utf8(precision);
        const auto models = voc::ct2_backend::load_model(
            std::filesystem::path(std::u8string(path.begin(), path.end())), "cuda",
            type.empty() ? "default" : type, device_index);
        *out = std::make_unique<VocCt2Translator>(*models).release();
    });
}

extern "C" VocCt2Status translate(VocCt2Translator* handle, const VocCt2Sequence* input, std::size_t batch_size,
                                  const VocCt2TranslationOptionsV1* options, const VocCt2TranslationBatch** out,
                                  char* error, std::size_t capacity) noexcept {
    if (out) *out = nullptr;
    return invoke(error, capacity, [&] {
        if (!handle || !out || (!input && batch_size)) throw std::invalid_argument("Invalid translation batch");
        ctranslate2::TranslationOptions config;
        config.return_scores = true;
        if (options) {
            if (options->size < sizeof(*options) || !options->beam_size || !options->hypotheses ||
                options->hypotheses > options->beam_size || !options->max_decoding_length)
                throw std::invalid_argument("Invalid translation options");
            config.beam_size = options->beam_size;
            config.num_hypotheses = options->hypotheses;
            config.max_decoding_length = options->max_decoding_length;
        }
        std::vector<std::vector<std::string>> sequences(batch_size);
        for (std::size_t i = 0; i < batch_size; ++i) {
            const auto& sequence = input[i];
            if (!sequence.tokens && sequence.count) throw std::invalid_argument("Missing translation tokens");
            sequences[i].reserve(sequence.count);
            for (std::size_t j = 0; j < sequence.count; ++j) sequences[i].push_back(utf8(sequence.tokens[j]));
        }
        auto result = sequences.empty() ? std::vector<ctranslate2::TranslationResult>{}
                                        : handle->translator.translate_batch(sequences, config);
        *out = new TranslationBatch(std::move(result));
    });
}

extern "C" void release_batch(const VocCt2TranslationBatch* batch) noexcept {
    delete static_cast<const TranslationBatch*>(batch);
}

extern "C" void destroy_translator(VocCt2Translator* handle) noexcept { delete handle; }

extern "C" VocCt2Text translator_device(const VocCt2Translator* handle, std::int32_t* index) noexcept {
    if (index) *index = handle ? handle->device_index : -1;
    return handle ? view("cuda") : VocCt2Text{};
}

extern "C" VocCt2Text translator_compute_type(const VocCt2Translator* handle) noexcept {
    return handle ? view(handle->compute_type) : VocCt2Text{};
}

const VocCt2TranslationApiV1 translation_api{
    sizeof(VocCt2TranslationApiV1), 1, create_translator, translate, release_batch, destroy_translator,
    translator_device, translator_compute_type
};

} // namespace

extern "C" __declspec(dllexport)
const void* voc_ct2_query(std::uint32_t operation, std::uint32_t version) noexcept {
    return operation == VOC_CT2_TRANSLATE && version == translation_api.version ? &translation_api : nullptr;
}

}
