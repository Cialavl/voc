#include <windows.h>
#include <cstdio>
import std;
import voc.inference.backends.ctranslate2.translation_gpu;

namespace {

struct Module {
    HMODULE handle;
    ~Module() { if (handle) FreeLibrary(handle); }
};

VocCt2Text text(std::u8string_view value) {
    return {reinterpret_cast<const char*>(value.data()), value.size()};
}

std::string_view view(VocCt2Text value) {
    return {value.data, value.size};
}

}

int wmain(int argc, wchar_t** argv) {
    if (argc < 4) {
        std::println(stderr, "Usage: ct2_translation_consumer DLL MODEL TOKEN... [-- TOKEN...]");
        return 1;
    }
    const auto dll = std::filesystem::absolute(argv[1]);
    const Module module{LoadLibraryExW(dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)};
    if (!module.handle) {
        std::println(stderr, "Failed to load CT2 GPU module ({})", GetLastError());
        return 1;
    }
    const auto query = reinterpret_cast<VocCt2Query>(GetProcAddress(module.handle, "voc_ct2_query"));
    const auto* api = query ? static_cast<const VocCt2TranslationApiV1*>(query(VOC_CT2_TRANSLATE, 1)) : nullptr;
    if (!api || api->version != 1 || api->size < sizeof(*api)) {
        std::println(stderr, "CT2 GPU translation v1 is unsupported");
        return 3;
    }
    if (query(VOC_CT2_TRANSLATE, 0) || query(0, 1)) return 1;

    std::vector<std::vector<std::u8string>> tokens(1);
    for (int i = 3; i < argc; ++i) {
        if (std::wstring_view(argv[i]) == L"--") tokens.emplace_back();
        else tokens.back().push_back(std::filesystem::path(argv[i]).u8string());
    }
    std::vector<std::vector<VocCt2Text>> token_views(tokens.size());
    std::vector<VocCt2Sequence> input;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        for (const auto& token : tokens[i]) token_views[i].push_back(text(token));
        input.push_back({token_views[i].data(), token_views[i].size()});
    }
    const auto folder = std::filesystem::absolute(argv[2]).u8string();
    char error[1024]{};
    VocCt2Translator* handle = nullptr;
    if (api->create(text(folder), 0, text(u8"float32"), &handle, error, sizeof(error)) != VOC_CT2_OK) {
        std::println(stderr, "CT2 create: {}", error);
        return 1;
    }
    std::unique_ptr<VocCt2Translator, decltype(api->destroy)> session(handle, api->destroy);
    std::int32_t index = -1;
    const auto device = api->device(session.get(), &index);
    if (view(device) != "cuda" || index != 0 || view(api->compute_type(session.get())) != "float32") return 1;
    std::println("device={}:{} compute_type={}", view(device), index, view(api->compute_type(session.get())));

    const VocCt2TranslationOptionsV1 options{sizeof(options), 2, 2, 256};
    const VocCt2TranslationBatch* batch = nullptr;
    if (api->translate_batch(session.get(), input.data(), input.size(), &options, &batch, error, sizeof(error)) != VOC_CT2_OK) {
        std::println(stderr, "CT2 translate: {}", error);
        return 1;
    }
    std::unique_ptr<const VocCt2TranslationBatch, decltype(api->release_batch)> result(batch, api->release_batch);
    session.reset(); // A returned batch must outlive the execution session.
    if (result->count != input.size()) return 1;
    for (std::size_t i = 0; i < result->count; ++i) {
        for (const auto& candidate : std::span(result->translations[i].hypotheses, result->translations[i].count)) {
            std::print("{} {:.6f}", i, candidate.score);
            for (const auto& token : std::span(candidate.text.tokens, candidate.text.count)) std::print(" {}", view(token));
            std::println();
        }
    }
    return 0;
}
