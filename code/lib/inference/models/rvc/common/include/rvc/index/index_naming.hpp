#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace rvc::index {

/// 官方 train/train_index.py 的索引文件名分量。
///
/// 官方命名（train_index.py 的 trained_pattern / added_pattern / added_name）：
///   {trained|added}_IVF{nlist}_Flat_nprobe_{nprobe}_{experiment}_{version}[_spkid{id}].index
/// 其中 experiment 是模型名去掉 _e<N>_s<N> 后缀（见 infer/vc/utils.py 的
/// get_index_path_from_model），version 只有 v1 / v2；speaker_id 只在官方
/// multispeaker_manifest.json 提供说话人 id 时追加。
struct IvfIndexNameParts {
    /// true = trained_*.index（只有 quantizer），false = added_*.index（含全部向量）。
    bool trained = false;
    /// 倒排表数（官方 n_ivf = max(1, min(16*sqrt(N), N//39))）。
    int64_t nlist = 0;
    /// 写进文件的 nprobe（官方固定 1）。
    int64_t nprobe = 1;
    /// 实验名（官方 experiment_name）。允许包含下划线。
    std::string experiment;
    /// 版本 "v1" / "v2"（解析时归一化为小写）。
    std::string version;
    /// 官方 _spkid<N> 后缀；单说话人（官方 speaker_id is None）时为空。
    std::optional<int64_t> speaker_id;
};

/// 按官方命名拼出文件名（不含目录）。experiment / version 为空时省略对应段，
/// speaker_id 有值时追加 _spkid<N>。
std::string make_ivf_index_name(const IvfIndexNameParts& parts);

/// 解析官方命名；不是 added_/trained_ IVF 名称、版本不是 v1|v2、experiment
/// 为空时返回 nullopt。关键字（added/trained/IVF/Flat/nprobe/spkid/v1/v2）
/// 大小写不敏感（对齐官方 re.IGNORECASE），experiment 原样保留；解析从右侧
/// 开始（先剥 _spkid<N>，再取版本，剩下的是可含下划线的 experiment）。
std::optional<IvfIndexNameParts> parse_ivf_index_name(std::string_view file_name);

/// 判断文件名是否是对应 experiment + version 的 IVF 索引（trained/added 都算，
/// 与官方 get_index_path_from_model 的 standard_match 语义一致）。
/// experiment / version 比较大小写不敏感；无法解析时返回 false。
bool matches_index_for_experiment(std::string_view file_name,
                                  std::string_view experiment,
                                  std::string_view version);

}  // namespace rvc::index
