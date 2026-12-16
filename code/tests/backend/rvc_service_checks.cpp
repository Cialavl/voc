// R02/R21 的共享纯规则头（与 offline_backend.cpp / model_catalog.cpp 共用同一实现）。
#include "../../backend/compute/rvc/contracts/rvc_offline_rules.h"

import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.rules;
import voc.foundation.paths;

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void check_speaker_rules() {
    using voc::validate_rvc_speaker_id;
    // Declared speaker_info: only declared ids are accepted; error lists declared ids in order.
    const std::int64_t declared[] = {0, 2, 5};
    require(validate_rvc_speaker_id(0, 3, declared).has_value(), "declared speaker 0 must pass");
    require(validate_rvc_speaker_id(2, 3, declared).has_value(), "declared speaker 2 must pass");
    require(validate_rvc_speaker_id(5, 3, declared).has_value(),
            "declared speaker_info is authoritative even outside n_spk");
    const auto undeclared = validate_rvc_speaker_id(1, 3, declared);
    require(!undeclared.has_value(), "undeclared speaker id must be rejected");
    require(undeclared.error() == "说话人 ID 1 未被该模型声明，可用 ID：0, 2, 5",
            "undeclared speaker error text/available list changed");
    const auto negative_declared = validate_rvc_speaker_id(-1, 3, declared);
    require(!negative_declared.has_value() && negative_declared.error().contains("未被该模型声明"),
            "negative id with declared list must use declared-list error");

    // No speaker_info: fall back to [0, n_spk); n_spk <= 0 means unconstrained.
    require(validate_rvc_speaker_id(0, 3, {}).has_value(), "speaker 0 in 0..2 must pass");
    require(validate_rvc_speaker_id(2, 3, {}).has_value(), "speaker 2 in 0..2 must pass");
    const auto too_large = validate_rvc_speaker_id(3, 3, {});
    require(!too_large.has_value(), "speaker 3 with n_spk=3 must be rejected");
    require(too_large.error() == "说话人 ID 3 超出模型说话人范围（可用 ID：0..2）",
            "range error text changed");
    const auto negative = validate_rvc_speaker_id(-1, 3, {});
    require(!negative.has_value() && negative.error().contains("0..2"),
            "negative speaker id with range must be rejected");
    require(validate_rvc_speaker_id(0, 1, {}).has_value(), "single-speaker model accepts 0");
    require(!validate_rvc_speaker_id(1, 1, {}).has_value(), "single-speaker model rejects 1");
    require(validate_rvc_speaker_id(-7, 0, {}).has_value(), "n_spk=0 leaves speaker id unconstrained");
    require(validate_rvc_speaker_id(99, 0, {}).has_value(), "missing metadata leaves speaker id unconstrained");
    require(validate_rvc_speaker_id(99, -1, {}).has_value(), "negative count leaves speaker id unconstrained");
}

void check_batch_rules() {
    using voc::rvc_batch_input_supported;
    for (const std::string_view ext : {".wav", ".wave", ".flac", ".mp3", ".m4a", ".aac", ".wma", ".mp4"}) {
        require(rvc_batch_input_supported(ext), "supported batch extension rejected: " + std::string(ext));
    }
    for (const std::string_view ext : {"", ".", ".ogg", ".opus", ".WAV", ".wav.tmp", "wav", ".txt", ".pth"}) {
        require(!rvc_batch_input_supported(ext), "unsupported batch extension accepted: " + std::string(ext));
    }

    using voc::rvc_batch_should_skip_existing;
    require(rvc_batch_should_skip_existing(false, true), "existing output must be skipped when overwrite=false");
    require(!rvc_batch_should_skip_existing(false, false), "missing output must be converted");
    require(!rvc_batch_should_skip_existing(true, true), "overwrite=true must reconvert existing output");
    require(!rvc_batch_should_skip_existing(true, false), "overwrite=true still converts missing output");

    using voc::rvc_output_conflict;
    require(rvc_output_conflict(true, false), "existing output with force=false must be rejected");
    require(!rvc_output_conflict(true, true), "existing output with force=true is allowed");
    require(!rvc_output_conflict(false, false), "missing output with force=false is allowed");
    require(!rvc_output_conflict(false, true), "missing output with force=true is allowed");
}

void check_model_tool_option_rules() {
    using voc::parse_rvc_sample_rate_option;
    require(!parse_rvc_sample_rate_option("").has_value(), "empty sample rate means automatic");
    require(parse_rvc_sample_rate_option("32k") == 32000 && parse_rvc_sample_rate_option("32000") == 32000,
            "32k/32000 mapping changed");
    require(parse_rvc_sample_rate_option("40k") == 40000 && parse_rvc_sample_rate_option("40000") == 40000,
            "40k/40000 mapping changed");
    require(parse_rvc_sample_rate_option("48k") == 48000 && parse_rvc_sample_rate_option("48000") == 48000,
            "48k/48000 mapping changed");
    for (const std::string_view text : {"16k", "44k", "48000hz", " 32k", "32k ", "48K", "auto", "0", "-1"}) {
        require(!parse_rvc_sample_rate_option(text).has_value(),
                "unknown sample rate text must stay automatic: '" + std::string(text) + "'");
    }

    using voc::rvc_merge_alpha_valid;
    require(rvc_merge_alpha_valid(0.0), "alpha 0 must be valid");
    require(rvc_merge_alpha_valid(0.5), "alpha 0.5 must be valid");
    require(rvc_merge_alpha_valid(1.0), "alpha 1 must be valid");
    require(!rvc_merge_alpha_valid(-0.01), "negative alpha must be rejected");
    require(!rvc_merge_alpha_valid(1.01), "alpha > 1 must be rejected");
    require(!rvc_merge_alpha_valid(std::numeric_limits<double>::quiet_NaN()), "NaN alpha must be rejected");
    require(!rvc_merge_alpha_valid(std::numeric_limits<double>::infinity()), "infinite alpha must be rejected");

    using voc::rvc_f0_override_option;
    require(rvc_f0_override_option(0) == 0, "f0=0 must be an explicit override");
    require(rvc_f0_override_option(1) == 1, "f0=1 must be an explicit override");
    for (const int f0 : {-1, 2, 99}) {
        require(!rvc_f0_override_option(f0).has_value(), "non 0/1 f0 must stay automatic");
    }
}

// R02：同一缓存会话连续 A/B 请求时，管线选项必须逐次由本次请求重建（纯规则无状态、不复用上次值）。
void check_effective_pipeline_rules() {
    using namespace voc;
    RvcOptions a;
    a.pitch = 12;
    a.index_rate = 0.5F;
    a.protect = 0.2F;
    a.rms_mix = 0.8F;
    a.resample_sr = 32000;
    a.sid = 2;
    a.f0_method = "rmvpe";
    a.x_pad = -1;
    a.x_query = -1;
    a.x_center = -1;
    a.x_max = -1;
    RvcOptions b = a;
    b.pitch = -7;
    b.index_rate = 0.1F;
    b.protect = 0.6F;
    b.rms_mix = 0.3F;
    b.resample_sr = 48000;
    b.sid = 1;
    b.f0_method = "fcpe";
    b.x_pad = 5;
    b.x_query = -1;
    b.x_center = 10;
    b.x_max = -1;
    const RvcChunkProfile defaults{1, 5, 30, 32};

    const auto ea = rvc_effective_pipeline_options(a, true, defaults);
    require(ea.f0_up_key == 12 && ea.index_rate == 0.5F && ea.protect == 0.2F && ea.rms_mix_rate == 0.8F &&
                ea.resample_sr == 32000 && ea.sid == 2 && ea.f0_method == "rmvpe",
            "request A control fields were not mapped from A");
    require(ea.x_pad == 1 && ea.x_query == 5 && ea.x_center == 30 && ea.x_max == 32,
            "request A automatic x_* must use device-profile defaults");

    // B 与 A 同用规则连续求值：B 的每个控制字段都来自 B，不得残留 A 的 32k/rmvpe/音高/sid。
    const auto eb = rvc_effective_pipeline_options(b, true, defaults);
    require(eb.f0_up_key == -7 && eb.index_rate == 0.1F && eb.protect == 0.6F && eb.rms_mix_rate == 0.3F &&
                eb.resample_sr == 48000 && eb.sid == 1 && eb.f0_method == "fcpe",
            "request B reused request A control fields");
    require(eb.x_pad == 5 && eb.x_query == 5 && eb.x_center == 10 && eb.x_max == 32,
            "request B explicit x_* overrides / device defaults wrong");
    require(eb.x_pad != ea.x_pad && eb.resample_sr != ea.resample_sr && eb.f0_method != ea.f0_method &&
                eb.sid != ea.sid,
            "request B options did not differ from A");

    // 再次求 A：B 之后 A 仍然得到自己的值（规则无持久状态；后端每次 convert 都会重新调用）。
    const auto ea_again = rvc_effective_pipeline_options(a, true, defaults);
    require(ea_again.f0_method == "rmvpe" && ea_again.resample_sr == 32000 && ea_again.x_pad == 1 &&
                ea_again.index_rate == 0.5F && ea_again.f0_up_key == 12,
            "request A options were polluted by a later B request");

    // fp16/显存档位的设备默认切段（3/10/60/65）同样只作为默认值传入，不被上一次请求覆盖污染。
    const auto eh = rvc_effective_pipeline_options(a, true, RvcChunkProfile{3, 10, 60, 65});
    require(eh.x_pad == 3 && eh.x_query == 10 && eh.x_center == 60 && eh.x_max == 65,
            "device half-precision chunk defaults not applied");

    // 不带 f0 的模型：有效算法固定 none（不加载音高模型），请求里的 fcpe 不生效。
    const auto eno = rvc_effective_pipeline_options(b, false, defaults);
    require(eno.f0_method == "none", "no-f0 model must normalize effective f0 to none");

    // 输出采样率必须与管线的实际重采样条件一致（仅 resample_sr>=16000 且不同于模型采样率才重采样）。
    require(rvc_effective_output_sample_rate(48000, 0) == 48000, "resample_sr=0 must keep model rate");
    require(rvc_effective_output_sample_rate(48000, 32000) == 32000, "48k->32k output rate wrong");
    require(rvc_effective_output_sample_rate(32000, 48000) == 48000, "32k->48k output rate wrong");
    require(rvc_effective_output_sample_rate(48000, 48000) == 48000, "equal rate must stay model rate");
    require(rvc_effective_output_sample_rate(48000, 16000) == 16000, "48k->16k output rate wrong");
    require(rvc_effective_output_sample_rate(40000, 12000) == 40000, "resample_sr<16000 must not resample");
    require(rvc_effective_output_sample_rate(40000, 40000) == 40000, "40k->40k must stay 40k");
}

std::string utf8_of(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

// R03：整批输出冲突预检 + 批内重名去重（真实临时目录 + 小文件）。
void check_batch_plan_rules() {
    namespace fs = std::filesystem;
    using namespace voc;
    const auto root = fs::temp_directory_path() /
        ("voc-rvc-batch-rules-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(root, ignored);
        }
    } cleanup{root};
    fs::create_directories(root / "a");
    fs::create_directories(root / "b");
    fs::create_directories(root / "out");
    const auto touch = [](const fs::path& path) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file << "audio";
        require(static_cast<bool>(file), "test fixture write failed: " + utf8_of(path));
    };
    touch(root / "a" / "same.wav");
    touch(root / "b" / "same.wav");
    touch(root / "a" / "x.wav");
    touch(root / "b" / "x.flac");
    touch(root / "a" / "Song.wav");
    touch(root / "b" / "song.wav");
    touch(root / "a" / "one.wav");
    touch(root / "a" / "two.wav");
    touch(root / "a" / "existing.wav");
    touch(root / "out" / "existing.wav");
    touch(root / "a" / "first.flac");
    touch(root / "b" / "first.wav");
    touch(root / "a" / "track.flac");
    touch(root / "b" / "Track.wav");
    touch(root / "a" / "src.wav");
    touch(root / "b" / "src.wav");

    const std::string out_dir = utf8_of(root / "out");
    const auto source = [](const fs::path& file) { return RvcBatchSource{utf8_of(file), {}}; };
    const auto plan_for = [&](std::vector<RvcBatchSource> sources, const std::string& output_dir, bool overwrite) {
        return plan_rvc_batch_outputs(std::span<const RvcBatchSource>(sources), output_dir, ".wav", overwrite);
    };

    for (bool overwrite : {false, true}) {
        const auto target = root / (overwrite ? "replace" : "keep");
        fs::create_directories(target);
        const auto a = root / "a" / L"ÄЖΣ.wav", b = root / "b" / L"äжσ.wav";
        touch(a);
        touch(b);
        const auto plan = plan_for({source(a), source(b)}, utf8_of(target), overwrite);
        require(plan && plan->items.size() == 2 && plan->items.back().renamed, "Unicode case collision");
        for (int i = 0; i < 2; ++i) {
            require(!plan->items[i].skip_existing, "unexpected skip");
            std::ofstream(to_path(plan->items[i].output)) << i;
        }
        require(std::ifstream(to_path(plan->items[0].output)).get() == '0' &&
                std::ifstream(to_path(plan->items[1].output)).get() == '1' &&
                fs::file_size(a) == 5 && fs::file_size(b) == 5, "Unicode outputs must remain distinct");
    }

    // 不同目录同名：后出现者追加 _2，重新指向最终唯一路径；记录重命名日志。
    {
        const auto plan = plan_for({source(root / "a" / "same.wav"), source(root / "b" / "same.wav")}, out_dir, true);
        require(plan.has_value(), "same-name different-dir plan was rejected: " + (plan ? "" : plan.error()));
        require(plan->items.size() == 2, "same-name different-dir item count wrong");
        const std::string first = utf8_of(root / "out" / "same.wav");
        const std::string second = utf8_of(root / "out" / "same_2.wav");
        require(plan->items[0].output == first && !plan->items[0].renamed &&
                    plan->items[0].requested_output == first,
                "first same-name item must keep its planned output");
        require(plan->items[1].renamed && plan->items[1].requested_output == first &&
                    plan->items[1].output == second,
                "second same-name item was not renamed to _2");
        require(plan->renames.size() == 1 && plan->renames[0].contains("same_2.wav"),
                "rename log missing for same-name different-dir");
    }

    // 同名不同扩展名（x.wav / x.flac 目标都是 WAV）：同样计入批内重名。
    {
        const auto plan = plan_for({source(root / "a" / "x.wav"), source(root / "b" / "x.flac")}, out_dir, true);
        require(plan.has_value(), "same-stem different-extension plan was rejected");
        require(plan->items.size() == 2 && plan->items[0].output == utf8_of(root / "out" / "x.wav") &&
                    plan->items[1].renamed && plan->items[1].output == utf8_of(root / "out" / "x_2.wav"),
                "same-stem different-extension rename wrong");
    }

    // 大小写差异（Song.wav / song.wav）在 Windows 上是同一输出路径：必须判定重名。
    {
        const auto plan = plan_for({source(root / "a" / "Song.wav"), source(root / "b" / "song.wav")}, out_dir, true);
        require(plan.has_value(), "case-difference plan was rejected");
        require(plan->items.size() == 2 && !plan->items[0].renamed &&
                    plan->items[0].output == utf8_of(root / "out" / "Song.wav"),
                "first case-difference output wrong");
        require(plan->items[1].renamed && plan->items[1].requested_output == utf8_of(root / "out" / "song.wav") &&
                    plan->items[1].output == utf8_of(root / "out" / "song_2.wav"),
                "case-difference duplicate output was not renamed");
    }

    // 无冲突：不重命名、不记录日志。
    {
        const auto plan = plan_for({source(root / "a" / "one.wav"), source(root / "a" / "two.wav")}, out_dir, true);
        require(plan.has_value() && plan->items.size() == 2, "no-conflict plan failed");
        require(!plan->items[0].renamed && !plan->items[1].renamed && plan->renames.empty(),
                "no-conflict batch must not rename");
        require(plan->items[0].output == utf8_of(root / "out" / "one.wav") &&
                    plan->items[1].output == utf8_of(root / "out" / "two.wav"),
                "no-conflict output names wrong");
    }

    // 覆盖开/关：已存在的最终输出只在 overwrite=false 时跳过；两种模式都不重命名。
    {
        const auto skip = plan_for({source(root / "a" / "existing.wav")}, out_dir, false);
        require(skip.has_value() && skip->items.size() == 1 && skip->items[0].skip_existing &&
                    !skip->items[0].renamed && skip->items[0].output == utf8_of(root / "out" / "existing.wav"),
                "overwrite=false must mark existing output as skipped");
        const auto overwrite = plan_for({source(root / "a" / "existing.wav")}, out_dir, true);
        require(overwrite.has_value() && overwrite->items.size() == 1 && !overwrite->items[0].skip_existing &&
                    !overwrite->items[0].renamed,
                "overwrite=true must not skip existing output");
    }

    // 重复输入：按身份键去重，只保留先出现者。
    {
        const auto plan = plan_for({source(root / "a" / "one.wav"), source(root / "a" / "one.wav")}, out_dir, true);
        require(plan.has_value() && plan->items.size() == 1, "duplicate inputs were not deduplicated");
    }

    // 输出命中另一输入（A/first.flac -> B/first.wav 而 B/first.wav 也是输入）：整批拒绝，
    // 无论覆盖开关如何；错误指出冲突输出。
    for (const bool overwrite : {false, true}) {
        const auto rejected = plan_for({source(root / "a" / "first.flac"), source(root / "b" / "first.wav")},
                                       utf8_of(root / "b"), overwrite);
        require(!rejected.has_value(), "output hitting another input must reject the whole batch");
        require(rejected.error().contains("冲突") && rejected.error().contains("first.wav"),
                "output-hits-input error text must name the conflicting output: " + rejected.error());
    }

    // 大小写/别名差异的输出命中输入（b/track.wav 命中输入 B/Track.wav）：同样整批拒绝。
    {
        const auto rejected = plan_for({source(root / "a" / "track.flac"), source(root / "b" / "Track.wav")},
                                       utf8_of(root / "b"), true);
        require(!rejected.has_value(), "case-insensitive output/input collision must reject the whole batch");
        require(rejected.error().contains("冲突"), "case-insensitive collision error text missing conflict");
    }

    // 已有文件身份别名（硬链接）：输出 out/src.wav 与输入 a/src.wav 是同一文件（路径键不同）。
    {
        std::error_code hardlink_error;
        fs::create_hard_link(root / "a" / "src.wav", root / "out" / "src.wav", hardlink_error);
        if (!hardlink_error) {
            const auto rejected = plan_for({source(root / "a" / "src.wav"), source(root / "b" / "src.wav")}, out_dir, true);
            require(!rejected.has_value(), "hardlink alias output must be rejected");
            require(rejected.error().contains("等价文件身份"), "hardlink alias error must name file identity");
        }
    }
}

// R21：资源清单/加载前检查共用规则（固定路径、按 if_f0/算法/设备列出、提示同源）。
void check_rvc_asset_rules() {
    using namespace voc;
    require(kRvcHubertWeightsPath == "assets/hubert_base/pytorch_model.bin" &&
                kRvcHubertConfigPath == "assets/hubert_base/config.json" &&
                kRvcRmvpePath == "assets/rmvpe/rmvpe.pt" && kRvcFcpePath == "assets/fcpe/fcpe.pt" &&
                kRvcFcpeDmlGraphPath == "assets/onnx/fcpe.onnx",
            "RVC asset path constants changed");

    // 不带 f0 的模型：特征阶段仍需 HuBERT 权重 + 配置，且不要求任何音高模型。
    {
        const auto assets = rvc_required_assets(RvcAssetSelection{false, "rmvpe", false});
        require(assets.size() == 2, "no-f0 model must require only HuBERT weights + config");
        require(assets[0].relative_path == "assets/hubert_base/pytorch_model.bin" && assets[0].required &&
                    assets[1].relative_path == "assets/hubert_base/config.json" && assets[1].required,
                "HuBERT group must always list pytorch_model.bin and config.json together");
    }
    // rmvpe：固定 assets/rmvpe/rmvpe.pt；不再扫描任意首个 .pt/.onnx。
    {
        const auto assets = rvc_required_assets(RvcAssetSelection{true, "rmvpe", false});
        require(assets.size() == 3, "rmvpe selection must list HuBERT pair + fixed rmvpe.pt");
        require(assets[2].relative_path == "assets/rmvpe/rmvpe.pt" && assets[2].required,
                "rmvpe must use fixed assets/rmvpe/rmvpe.pt");
        for (const auto& asset : assets) {
            require(asset.relative_path != "assets/rmvpe/rmvpe.onnx", "rmvpe ONNX must not be listed");
        }
    }
    // pm：纯 Praat AC 移植，不要求音高模型文件（即使 DirectML）。
    {
        const auto assets = rvc_required_assets(RvcAssetSelection{true, "pm", true});
        require(assets.size() == 2, "pm f0 must not require RMVPE/FCPE assets");
    }
    // fcpe（CPU/CUDA）：必须 assets/fcpe/fcpe.pt；不列可选 ONNX 图。
    {
        const auto assets = rvc_required_assets(RvcAssetSelection{true, "fcpe", false});
        require(assets.size() == 3, "fcpe CPU/CUDA selection must list fcpe.pt");
        require(assets[2].relative_path == "assets/fcpe/fcpe.pt" && assets[2].required,
                "fcpe must require assets/fcpe/fcpe.pt");
        require(assets[2].hint.contains("export_fcpe.py"), "fcpe missing hint lost");
    }
    // fcpe + DirectML：fcpe.pt 仍必需；额外列出可选 fcpe.onnx（required=false）。
    {
        const auto assets = rvc_required_assets(RvcAssetSelection{true, "fcpe", true});
        require(assets.size() == 4, "fcpe DirectML selection must list fcpe.pt + optional fcpe.onnx");
        require(assets[2].relative_path == "assets/fcpe/fcpe.pt" && assets[2].required,
                "fcpe.pt must stay required under DirectML");
        require(assets[3].relative_path == "assets/onnx/fcpe.onnx" && !assets[3].required,
                "fcpe.onnx must be optional and only listed for DirectML");
    }
    // 未知/空算法：不追加音高资源（管线会按不支持报错，不会误报缺少某个音高模型）。
    {
        require(rvc_required_assets(RvcAssetSelection{true, "", false}).size() == 2 &&
                    rvc_required_assets(RvcAssetSelection{true, "bogus", false}).size() == 2,
                "unknown f0 method must not require pitch assets");
    }
    // 缺失提示与列表同源。
    {
        const auto rmvpe = rvc_required_assets(RvcAssetSelection{true, "rmvpe", false});
        require(rvc_missing_asset_message(rmvpe[2], "C:\\rvc\\assets\\rmvpe\\rmvpe.pt") ==
                    "缺少 RMVPE 权重：C:\\rvc\\assets\\rmvpe\\rmvpe.pt",
                "rmvpe missing message changed: " + rvc_missing_asset_message(rmvpe[2], "C:\\rvc\\assets\\rmvpe\\rmvpe.pt"));
        require(rvc_missing_asset_message(rmvpe[0], "C:\\rvc\\bin") == "缺少 HuBERT 权重：C:\\rvc\\bin",
                "HuBERT weight missing message changed");
        require(rvc_missing_asset_message(rmvpe[1], "C:\\rvc\\cfg") == "缺少 HuBERT 配置：C:\\rvc\\cfg",
                "HuBERT config missing message changed");
        const auto fcpe = rvc_required_assets(RvcAssetSelection{true, "fcpe", false});
        const std::string message = rvc_missing_asset_message(fcpe[2], "X:\\fcpe.pt");
        require(message.starts_with("缺少 FCPE 模型：X:\\fcpe.pt") && message.contains("export_fcpe.py"),
                "fcpe missing message/hint changed: " + message);
    }
    // 配置枚举 → 算法名。
    require(rvc_f0_method_name(0) == "rmvpe" && rvc_f0_method_name(1) == "pm" && rvc_f0_method_name(2) == "fcpe" &&
                rvc_f0_method_name(7) == "rmvpe",
            "rvc_f0_method_name mapping changed");
}

} // namespace

int main() {
    try {
        check_speaker_rules();
        check_batch_rules();
        check_model_tool_option_rules();
        check_effective_pipeline_rules();
        check_batch_plan_rules();
        check_rvc_asset_rules();
        std::println("backend.rvc_service checks passed: speaker, batch/overwrite, sample-rate/alpha/f0, "
                     "effective pipeline options (R02), batch output preflight (R03), RVC asset rules (R21)");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.rvc_service failed: {}", error.what());
        return 1;
    }
}
