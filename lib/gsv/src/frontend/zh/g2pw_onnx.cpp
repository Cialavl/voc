// ============================================================================
// src/frontend/zh/g2pw_onnx.cpp —— G2PW 多音字 ONNX 推理（动态加载 onnxruntime）
// 实现说明见 g2pw_onnx.hpp
// ============================================================================
#include "frontend/zh/g2pw_onnx.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/utf8.hpp"
#include "frontend/zh/zh_internal.hpp"

#if defined(GSV_WITH_G2PW)
#include "tools/vocsp/gsv_model_assets.h"
#include <windows.h>

#include <onnxruntime_c_api.h>
#endif

namespace gsv::frontend::zh {

#if defined(GSV_WITH_G2PW)
namespace {

constexpr int64_t kNumLabels = 1305;

std::wstring to_wide(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring wide(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), size);
    return wide;
}

std::vector<std::uint32_t> copy_u32(const data::GsvfFile& file, std::string_view name) {
    const std::span<const std::uint32_t> span = file.u32_span(file.section(name));
    return std::vector<std::uint32_t>(span.begin(), span.end());
}

class OrtLoader {
public:
    OrtLoader() = default;
    ~OrtLoader() {
        if (module_ != nullptr) {
            FreeLibrary(module_);
        }
    }
    OrtLoader(const OrtLoader&) = delete;
    OrtLoader& operator=(const OrtLoader&) = delete;

    bool load(std::string* error) {
        // 候选顺序：GSV_ORT_DLL -> exe 同目录 -> 裸名（会先命中 System32 里的旧版，故放在最后）
        std::vector<std::wstring> candidates;
        if (const char* env = std::getenv("GSV_ORT_DLL"); env != nullptr && *env != '\0') {
            candidates.push_back(to_wide(env));
        }
        {
            wchar_t exe_path[MAX_PATH] = {0};
            if (GetModuleFileNameW(nullptr, exe_path, MAX_PATH) > 0) {
                std::wstring path(exe_path);
                const std::size_t slash = path.find_last_of(L"\\/");
                if (slash != std::wstring::npos) {
                    candidates.push_back(path.substr(0, slash + 1) + L"onnxruntime.dll");
                }
            }
        }
        candidates.push_back(L"onnxruntime.dll");

        std::string last_error;
        for (const std::wstring& candidate : candidates) {
            HMODULE module = LoadLibraryW(candidate.c_str());
            if (module == nullptr) {
                continue;
            }
            const auto get_base =
                reinterpret_cast<const OrtApiBase* (*)(void)>(GetProcAddress(module, "OrtGetApiBase"));
            if (get_base == nullptr) {
                FreeLibrary(module);
                last_error = "DLL 缺少 OrtGetApiBase 导出";
                continue;
            }
            const OrtApiBase* base = get_base();
            // 头文件是 1.20（API 20）编译的，但 OrtApi 只追加字段；旧 DLL（如系统自带 1.17）
            // 用低版本号取到同一张函数表，本文件只调用各版本都有的基础函数，可安全降级。
            for (const int version : {ORT_API_VERSION, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1}) {
                const OrtApi* api = base->GetApi(version);
                if (api != nullptr) {
                    module_ = module;
                    api_ = api;
                    api_version_ = version;
                    return true;
                }
            }
            FreeLibrary(module);
            last_error = "DLL 版本不支持（GetApi 全部返回空）";
        }
        *error = "无法加载可用的 onnxruntime.dll（可用 GSV_ORT_DLL 指向 1.20+ 的 DLL；"
                 "或把 DLL 放到 exe 目录）: " +
                 last_error;
        return false;
    }

    const OrtApi* api() const { return api_; }
    int api_version() const { return api_version_; }

private:
    HMODULE module_ = nullptr;
    const OrtApi* api_ = nullptr;
    int api_version_ = 0;
};

}  // namespace
#endif

struct G2PWOnnx::Impl {
    bool ready = false;
#if defined(GSV_WITH_G2PW)
    OrtLoader loader;
    const OrtApi* ort = nullptr;
    OrtEnv* env = nullptr;
    OrtSession* session = nullptr;
    OrtMemoryInfo* memory_info = nullptr;
    mutable std::mutex run_mutex;

    data::GsvfFile chars_file;
    data::GsvfFile bopomofo_file;
    data::GsvfFile bert_file;

    std::vector<std::string_view> labels;
    std::vector<std::uint32_t> chars;
    std::unordered_map<std::uint32_t, std::uint32_t> char_index;
    std::span<const std::uint8_t> mask_bits;
    std::int64_t row_bytes = 0;

    std::unordered_map<std::string, std::string_view> bopomofo2pinyin;

    std::uint32_t bert_first = 0;
    std::uint32_t bert_last = 0;
    std::int64_t cls_id = 101;
    std::int64_t sep_id = 102;
    std::int64_t unk_id = 100;
    std::vector<std::uint32_t> cjk_ids;
    std::unordered_map<std::uint32_t, std::uint32_t> punct_ids;
    std::unordered_map<std::uint32_t, std::uint32_t> extra_ids;
    std::unordered_map<std::uint32_t, std::uint32_t> fold_ids;
    std::vector<std::uint32_t> ascii_ids;

    const char* input_names[6] = {"input_ids", "token_type_ids", "attention_mask",
                                  "phoneme_mask", "char_ids", "position_ids"};
    const char* output_names[1] = {"probs"};

    std::int64_t bert_id(char32_t cp) const {
        if (cp >= bert_first && cp <= bert_last) {
            return cjk_ids[static_cast<std::size_t>(cp - bert_first)];
        }
        if (const auto it = punct_ids.find(cp); it != punct_ids.end()) {
            return it->second;
        }
        if (const auto it = extra_ids.find(cp); it != extra_ids.end()) {
            return it->second;
        }
        if (const auto it = fold_ids.find(cp); it != fold_ids.end()) {
            return it->second;
        }
        if (cp >= 0x20 && cp <= 0x7E) {
            const std::uint32_t id = ascii_ids[static_cast<std::size_t>(cp - 0x20)];
            if (id != 0xFFFFFFFFu) {
                return id;
            }
        }
        return unk_id;
    }

    void release_all() {
        if (ort == nullptr) {
            return;
        }
        if (session != nullptr) {
            ort->ReleaseSession(session);
            session = nullptr;
        }
        if (memory_info != nullptr) {
            ort->ReleaseMemoryInfo(memory_info);
            memory_info = nullptr;
        }
        if (env != nullptr) {
            ort->ReleaseEnv(env);
            env = nullptr;
        }
    }

    ~Impl() { release_all(); }
#endif
};

G2PWOnnx::G2PWOnnx() : impl_(std::make_unique<Impl>()) {}
G2PWOnnx::~G2PWOnnx() = default;
G2PWOnnx::G2PWOnnx(G2PWOnnx&&) noexcept = default;
G2PWOnnx& G2PWOnnx::operator=(G2PWOnnx&&) noexcept = default;
bool G2PWOnnx::ready() const noexcept { return impl_->ready; }

std::optional<Error> G2PWOnnx::load(const std::filesystem::path& data_dir, std::unique_ptr<G2PWOnnx>* out) {
#if !defined(GSV_WITH_G2PW)
    (void)data_dir;
    (void)out;
    return Error{"g2pw_onnx", "本构建未启用 G2PW ONNX（GSV_WITH_G2PW=0）", {}};
#else
    std::unique_ptr<G2PWOnnx> instance(new G2PWOnnx());
    Impl& impl = *instance->impl_;
    const std::filesystem::path g2pw = data_dir / "g2pw";

    std::string error;
    if (!impl.loader.load(&error)) {
        return Error{"g2pw_onnx", error, {}};
    }
    impl.ort = impl.loader.api();

    // ---- chars.bin ----
    if (auto err = data::GsvfFile::open(g2pw / "chars.bin", &impl.chars_file)) {
        return err;
    }
    if (impl.chars_file.kind() != 10) {
        return Error{"g2pw_onnx", "g2pw/chars.bin kind != 10", {}};
    }
    impl.labels = impl.chars_file.string_pool("labels");
    const std::vector<std::uint32_t> meta = copy_u32(impl.chars_file, "meta");
    impl.chars = copy_u32(impl.chars_file, "chars");
    impl.mask_bits = impl.chars_file.section("mask_bits");
    if (meta.size() != 4 || impl.chars.empty() || impl.labels.empty()) {
        return Error{"g2pw_onnx", "g2pw/chars.bin arrays mismatch", {}};
    }
    impl.row_bytes = static_cast<std::int64_t>(meta[2]);
    if (impl.row_bytes <= 0 ||
        impl.mask_bits.size() != impl.chars.size() * static_cast<std::size_t>(impl.row_bytes)) {
        return Error{"g2pw_onnx", "g2pw/chars.bin mask_bits size mismatch", {}};
    }
    impl.char_index.reserve(impl.chars.size());
    for (std::size_t i = 0; i < impl.chars.size(); ++i) {
        impl.char_index.emplace(impl.chars[i], static_cast<std::uint32_t>(i));
    }

    // ---- bopomofo2pinyin.bin ----
    if (auto err = data::GsvfFile::open(g2pw / "bopomofo2pinyin.bin", &impl.bopomofo_file)) {
        return err;
    }
    if (impl.bopomofo_file.kind() != 12) {
        return Error{"g2pw_onnx", "g2pw/bopomofo2pinyin.bin kind != 12", {}};
    }
    {
        const std::vector<std::string_view> bopomofo = impl.bopomofo_file.string_pool("bopomofo");
        const std::vector<std::string_view> pinyin = impl.bopomofo_file.string_pool("pinyin");
        if (bopomofo.empty() || bopomofo.size() != pinyin.size()) {
            return Error{"g2pw_onnx", "g2pw/bopomofo2pinyin.bin pools mismatch", {}};
        }
        for (std::size_t i = 0; i < bopomofo.size(); ++i) {
            impl.bopomofo2pinyin.emplace(std::string(bopomofo[i]), pinyin[i]);
        }
    }

    // ---- bert_chars.bin ----
    if (auto err = data::GsvfFile::open(data_dir / "bert_chars.bin", &impl.bert_file)) {
        return err;
    }
    if (impl.bert_file.kind() != 15) {
        return Error{"g2pw_onnx", "bert_chars.bin kind != 15", {}};
    }
    {
        const std::vector<std::uint32_t> bmeta = copy_u32(impl.bert_file, "meta");
        const std::vector<std::uint32_t> bmeta2 = copy_u32(impl.bert_file, "meta2");
        if (bmeta.size() != 4 || bmeta2.size() != 4) {
            return Error{"g2pw_onnx", "bert_chars.bin meta mismatch", {}};
        }
        impl.bert_first = bmeta[0];
        impl.bert_last = bmeta[1];
        impl.cls_id = bmeta[2];
        impl.sep_id = bmeta[3];
        impl.unk_id = bmeta2[0];
        impl.cjk_ids = copy_u32(impl.bert_file, "cjk_ids");
        impl.ascii_ids = copy_u32(impl.bert_file, "ascii_ids");
        const auto load_map = [&impl](std::string_view cp_name, std::string_view id_name,
                                      std::unordered_map<std::uint32_t, std::uint32_t>* map) {
            const std::vector<std::uint32_t> cps = copy_u32(impl.bert_file, cp_name);
            const std::vector<std::uint32_t> ids = copy_u32(impl.bert_file, id_name);
            for (std::size_t i = 0; i < cps.size() && i < ids.size(); ++i) {
                map->emplace(cps[i], ids[i]);
            }
        };
        load_map("punct_cp", "punct_ids", &impl.punct_ids);
        load_map("extra_cp", "extra_ids", &impl.extra_ids);
        load_map("fold_cp", "fold_ids", &impl.fold_ids);
        if (impl.cjk_ids.size() != static_cast<std::size_t>(impl.bert_last - impl.bert_first + 1) ||
            impl.ascii_ids.size() != 95) {
            return Error{"g2pw_onnx", "bert_chars.bin table size mismatch", {}};
        }
    }

    // ---- onnxruntime session ----
    const std::filesystem::path model_path = g2pw / "g2pW.onnx";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(model_path, ec)) {
        try { voc::vocsp::fetch_g2pw_onnx(model_path); }
        catch (const std::exception& e) { return Error{"g2pw_onnx", e.what(), {}}; }
    }
    const OrtApi* ort = impl.ort;
    OrtStatus* status = ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "gsv_cpp", &impl.env);
    if (status != nullptr) {
        error = ort->GetErrorMessage(status);
        ort->ReleaseStatus(status);
        return Error{"g2pw_onnx", "CreateEnv 失败: " + error, {}};
    }
    OrtSessionOptions* options = nullptr;
    status = ort->CreateSessionOptions(&options);
    if (status == nullptr) {
        ort->SetIntraOpNumThreads(options, 2);
        ort->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL);
        ort->SetSessionExecutionMode(options, ORT_SEQUENTIAL);
        status = ort->CreateSession(impl.env, model_path.c_str(), options, &impl.session);
    }
    if (status != nullptr) {
        error = ort->GetErrorMessage(status);
        ort->ReleaseStatus(status);
        if (options != nullptr) {
            ort->ReleaseSessionOptions(options);
        }
        return Error{"g2pw_onnx", "CreateSession 失败: " + error, {}};
    }
    ort->ReleaseSessionOptions(options);
    status = ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl.memory_info);
    if (status != nullptr) {
        error = ort->GetErrorMessage(status);
        ort->ReleaseStatus(status);
        return Error{"g2pw_onnx", "CreateCpuMemoryInfo 失败: " + error, {}};
    }

    impl.ready = true;
    *out = std::move(instance);
    return std::nullopt;
#endif
}

std::optional<Error> G2PWOnnx::predict(std::string_view window_text,
                                       const std::vector<std::int32_t>& query_positions,
                                       std::vector<std::string>* out) const {
    out->clear();
    out->resize(query_positions.size());
#if !defined(GSV_WITH_G2PW)
    (void)window_text;
    return std::nullopt;
#else
    if (!impl_->ready) {
        return Error{"g2pw_onnx", "G2PWOnnx 未就绪", {}};
    }
    if (query_positions.empty()) {
        return std::nullopt;
    }
    Impl& impl = *impl_;
    const std::vector<char32_t> cps = to_cps(window_text);
    const std::size_t batch = query_positions.size();

    // 逐行构造；找不到字符的行先占位（空串 = 调用方回退 pypinyin）
    std::vector<std::size_t> rows_ok;
    rows_ok.reserve(batch);
    std::vector<std::vector<std::int64_t>> input_ids_rows;
    std::vector<std::vector<std::int64_t>> token_type_rows;
    std::vector<std::vector<std::int64_t>> attention_rows;
    std::vector<std::vector<float>> mask_rows;
    std::vector<std::int64_t> char_ids;
    std::vector<std::int64_t> position_ids;
    std::vector<char> valid;
    valid.reserve(batch);

    for (std::size_t r = 0; r < batch; ++r) {
        const std::int32_t position = query_positions[r];
        if (position < 0 || static_cast<std::size_t>(position) >= cps.size()) {
            valid.push_back(0);
            continue;
        }
        const char32_t cp = cps[static_cast<std::size_t>(position)];
        const auto it = impl.char_index.find(static_cast<std::uint32_t>(cp));
        if (it == impl.char_index.end()) {
            valid.push_back(0);
            continue;
        }
        valid.push_back(1);
        std::vector<std::int64_t> ids;
        ids.reserve(cps.size() + 2);
        ids.push_back(impl.cls_id);
        for (const char32_t c : cps) {
            ids.push_back(impl.bert_id(c));
        }
        ids.push_back(impl.sep_id);
        input_ids_rows.push_back(std::move(ids));
        token_type_rows.emplace_back(input_ids_rows.back().size(), 0);
        attention_rows.emplace_back(input_ids_rows.back().size(), 1);
        const std::size_t row = it->second;
        const std::uint8_t* bits = impl.mask_bits.data() + row * static_cast<std::size_t>(impl.row_bytes);
        std::vector<float> mask(static_cast<std::size_t>(kNumLabels), 0.0F);
        for (std::int64_t j = 0; j < kNumLabels; ++j) {
            if (bits[j >> 3] & (1u << (j & 7))) {
                mask[static_cast<std::size_t>(j)] = 1.0F;
            }
        }
        mask_rows.push_back(std::move(mask));
        char_ids.push_back(static_cast<std::int64_t>(row));
        position_ids.push_back(static_cast<std::int64_t>(position) + 1);
    }

    const int64_t real_batch = static_cast<int64_t>(input_ids_rows.size());
    if (real_batch == 0) {
        return std::nullopt;
    }
    std::size_t max_len = 0;
    for (const auto& row : input_ids_rows) {
        max_len = std::max(max_len, row.size());
    }
    std::vector<std::int64_t> input_ids(static_cast<std::size_t>(real_batch * static_cast<int64_t>(max_len)), 0);
    std::vector<std::int64_t> token_types(input_ids.size(), 0);
    std::vector<std::int64_t> attention(input_ids.size(), 0);
    for (std::size_t r = 0; r < input_ids_rows.size(); ++r) {
        std::copy(input_ids_rows[r].begin(), input_ids_rows[r].end(),
                  input_ids.begin() + static_cast<std::ptrdiff_t>(r * max_len));
        std::copy(attention_rows[r].begin(), attention_rows[r].end(),
                  attention.begin() + static_cast<std::ptrdiff_t>(r * max_len));
    }
    std::vector<float> phoneme_mask(static_cast<std::size_t>(real_batch) * static_cast<std::size_t>(kNumLabels));
    for (std::size_t r = 0; r < mask_rows.size(); ++r) {
        std::copy(mask_rows[r].begin(), mask_rows[r].end(),
                  phoneme_mask.begin() + static_cast<std::ptrdiff_t>(r * static_cast<std::size_t>(kNumLabels)));
    }

    const OrtApi* ort = impl.ort;
    const std::int64_t shape_ids[2] = {real_batch, static_cast<std::int64_t>(max_len)};
    const std::int64_t shape_batch[1] = {real_batch};
    const std::int64_t shape_mask[2] = {real_batch, kNumLabels};

    OrtValue* value_ids = nullptr;
    OrtValue* value_tt = nullptr;
    OrtValue* value_am = nullptr;
    OrtValue* value_pm = nullptr;
    OrtValue* value_char = nullptr;
    OrtValue* value_pos = nullptr;
    OrtValue* value_out = nullptr;
    const auto release = [&]() {
        for (OrtValue** value : {&value_ids, &value_tt, &value_am, &value_pm, &value_char, &value_pos, &value_out}) {
            if (*value != nullptr) {
                ort->ReleaseValue(*value);
                *value = nullptr;
            }
        }
    };
    const auto check = [&](OrtStatus* status, const char* what) -> std::optional<Error> {
        if (status == nullptr) {
            return std::nullopt;
        }
        const std::string message = ort->GetErrorMessage(status);
        ort->ReleaseStatus(status);
        return Error{"g2pw_onnx", std::string(what) + " 失败: " + message, {}};
    };

    std::optional<Error> failure;
    {
        std::lock_guard<std::mutex> lock(impl.run_mutex);
        failure = check(ort->CreateTensorWithDataAsOrtValue(
                            impl.memory_info, input_ids.data(), input_ids.size() * sizeof(std::int64_t), shape_ids, 2,
                            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &value_ids),
                        "CreateTensor(input_ids)");
        if (!failure) {
            failure = check(ort->CreateTensorWithDataAsOrtValue(
                                impl.memory_info, token_types.data(), token_types.size() * sizeof(std::int64_t),
                                shape_ids, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &value_tt),
                            "CreateTensor(token_type_ids)");
        }
        if (!failure) {
            failure = check(ort->CreateTensorWithDataAsOrtValue(
                                impl.memory_info, attention.data(), attention.size() * sizeof(std::int64_t), shape_ids, 2,
                                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &value_am),
                            "CreateTensor(attention_mask)");
        }
        if (!failure) {
            failure = check(ort->CreateTensorWithDataAsOrtValue(
                                impl.memory_info, phoneme_mask.data(), phoneme_mask.size() * sizeof(float), shape_mask, 2,
                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value_pm),
                            "CreateTensor(phoneme_mask)");
        }
        if (!failure) {
            failure = check(ort->CreateTensorWithDataAsOrtValue(impl.memory_info, char_ids.data(),
                                                                char_ids.size() * sizeof(std::int64_t), shape_batch, 1,
                                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &value_char),
                            "CreateTensor(char_ids)");
        }
        if (!failure) {
            failure = check(ort->CreateTensorWithDataAsOrtValue(impl.memory_info, position_ids.data(),
                                                                position_ids.size() * sizeof(std::int64_t), shape_batch,
                                                                1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &value_pos),
                            "CreateTensor(position_ids)");
        }
        if (!failure) {
            const OrtValue* inputs[6] = {value_ids, value_tt, value_am, value_pm, value_char, value_pos};
            failure = check(ort->Run(impl.session, nullptr, impl.input_names, inputs, 6, impl.output_names, 1,
                                     &value_out),
                            "Run");
        }
        if (!failure) {
            float* probs = nullptr;
            failure = check(ort->GetTensorMutableData(value_out, reinterpret_cast<void**>(&probs)), "GetTensorData");
            if (!failure) {
                std::size_t index = 0;
                for (std::size_t r = 0; r < batch; ++r) {
                    if (!valid[r]) {
                        continue;
                    }
                    const float* row = probs + (index++) * static_cast<std::size_t>(kNumLabels);
                    const auto best = std::max_element(row, row + kNumLabels);
                    const std::size_t label_index = static_cast<std::size_t>(best - row);
                    if (label_index >= impl.labels.size()) {
                        continue;
                    }
                    const std::string_view label = impl.labels[label_index];
                    if (label.size() < 2) {
                        continue;
                    }
                    const char tone = label.back();
                    const std::string_view base = label.substr(0, label.size() - 1);
                    const auto converted = impl.bopomofo2pinyin.find(std::string(base));
                    if (converted == impl.bopomofo2pinyin.end()) {
                        continue;
                    }
                    std::string pinyin(converted->second);
                    pinyin.push_back(tone);
                    (*out)[r] = std::move(pinyin);
                }
            }
        }
        release();
    }
    if (failure) {
        return failure;
    }
    return std::nullopt;
#endif
}

}  // namespace gsv::frontend::zh
