module;
#if defined(GSV_WITH_G2PW)
#include <windows.h>
#include <cstdio>

#include <onnxruntime_c_api.h>
#endif

module voc.models.g2pw;
import std;
import gsv.frontend.data;
import gsv.frontend.utf8;
#if defined(GSV_WITH_G2PW)
import voc.inference.backends.onnxruntime;
#endif

extern "C++" {
namespace gsv::frontend::zh {

#if defined(GSV_WITH_G2PW)
namespace {

constexpr int64_t kNumLabels = 1305;

std::vector<std::uint32_t> copy_u32(const data::GsvfFile& file, std::string_view name) {
    const std::span<const std::uint32_t> span = file.u32_span(file.section(name));
    return std::vector<std::uint32_t>(span.begin(), span.end());
}

}  // namespace
#endif

struct G2PWOnnx::Impl {
    bool ready = false;
#if defined(GSV_WITH_G2PW)
    std::unique_ptr<voc::onnxruntime::Session> session;
    std::filesystem::path model_path;
    bool accelerated = false;

    void open_cpu() {
        auto runtime = voc::onnxruntime::Runtime::cpu("gsv_cpp");
        const voc::onnxruntime::Options options{.intra_threads = 2};
        session = std::make_unique<voc::onnxruntime::Session>(std::move(runtime), model_path, options);
        accelerated = false;
    }

    void open() {
        const auto* setting = std::getenv("GSV_G2PW_DEVICE");
#ifdef VOC_G2PW_PREFER_DML
        constexpr auto default_device = "auto";
#else
        constexpr auto default_device = "cpu";
#endif
        const std::string_view device = setting && *setting ? setting : default_device;
        if (device == "auto" || device == "directml") {
            try {
                auto runtime = voc::onnxruntime::Runtime::directml("g2pw_dml");
                const voc::onnxruntime::Options options{
                    .provider = voc::onnxruntime::Provider::DirectMl, .intra_threads = 2};
                session = std::make_unique<voc::onnxruntime::Session>(std::move(runtime), model_path, options);
                accelerated = true;
                if (std::getenv("GSV_G2PW_DEBUG")) std::fprintf(stderr, "[g2pw] DirectML\n");
                return;
            } catch (const std::exception& e) {
                if (std::getenv("GSV_G2PW_DEBUG")) std::fprintf(stderr, "[g2pw] DirectML -> CPU: %s\n", e.what());
            }
        }
        open_cpu();
    }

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
    if (!std::filesystem::is_regular_file(model_path, ec))
        return Error{"g2pw_onnx", "未找到 g2pW.onnx", {}};
    try {
        impl.model_path = model_path;
        impl.open();
    } catch (const std::exception& error) {
        return Error{"g2pw_onnx", error.what(), {}};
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
    const std::vector<char32_t> cps = utf8::to_codepoints(window_text);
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

    const std::int64_t shape_ids[2] = {real_batch, static_cast<std::int64_t>(max_len)};
    const std::int64_t shape_batch[1] = {real_batch};
    const std::int64_t shape_mask[2] = {real_batch, kNumLabels};

    const voc::onnxruntime::TensorInput inputs[] = {
        {input_ids.data(), input_ids.size() * sizeof(std::int64_t), shape_ids, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
        {token_types.data(), token_types.size() * sizeof(std::int64_t), shape_ids, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
        {attention.data(), attention.size() * sizeof(std::int64_t), shape_ids, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
        {phoneme_mask.data(), phoneme_mask.size() * sizeof(float), shape_mask, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT},
        {char_ids.data(), char_ids.size() * sizeof(std::int64_t), shape_batch, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
        {position_ids.data(), position_ids.size() * sizeof(std::int64_t), shape_batch, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64},
    };
    try {
        std::lock_guard lock(impl.run_mutex);
        const auto result = [&] {
            try {
                return impl.session->run(impl.input_names, inputs, impl.output_names);
            } catch (const std::exception& error) {
                if (!impl.accelerated) throw;
                if (std::getenv("GSV_G2PW_DEBUG")) std::fprintf(stderr, "[g2pw] DirectML run -> CPU: %s\n", error.what());
                impl.open_cpu();
                return impl.session->run(impl.input_names, inputs, impl.output_names);
            }
        }();
        const auto info = result.front().info();
        if (info.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.elements != static_cast<std::size_t>(real_batch * kNumLabels))
            return Error{"g2pw_onnx", "ONNX 输出维度或类型不符", {}};
        const auto* probs = static_cast<const float*>(result.front().data());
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
    } catch (const std::exception& error) {
        return Error{"g2pw_onnx", error.what(), {}};
    }
    return std::nullopt;
#endif
}

}  // namespace gsv::frontend::zh
} // extern "C++"
