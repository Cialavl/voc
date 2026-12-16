export module voc.workflows.assets.history.result_catalog;
import std;

export namespace voc {

struct ResultItem {
    std::string path;
    std::string name;
    std::string module;   // 输出归属模块：longcat / gsv / rvc
    std::string format;   // 文件格式（WAV / FLAC / MP3 / M4A …）
    int sample_rate = 0;  // WAV 头可读；其它格式在预览解码后补（0 = 未知）
    int channels = 0;
    float seconds = 0.0f;
    std::uint64_t bytes = 0;
    std::int64_t write_time = 0;
    // R17：登记来源（本次任务/批次标签，如 "RVC 批量 · 输入目录 X"）；目录扫描项为空。
    std::string origin;
};

} // namespace voc

export namespace voc::workflows::assets {

struct AudioProbeInfo {
    int sample_rate = 0;
    int channels = 0;
    float seconds = 0.0f;
};

// 可选 WAV 头探测：仅对 .wav 调用；返回 true 才填充采样率/声道/时长。
// OutputHistory 注入 wav_info，CLI 规则测试可注入假探测或留空，不依赖音频/推理栈。
using AudioProbe = std::function<bool(const std::string& path, AudioProbeInfo& out)>;

bool is_audio_output_extension(std::string_view ext);

// 扩展名大写格式标签（不含点），例如 ".flac" -> "FLAC"。
std::string audio_format_label(std::string_view path);

// 扫描输出目录：
//   - output/longcat、output/gsv、output/rvc 分别归 longcat/gsv/rvc；
//   - 输出根目录的音频文件按旧布局归 longcat（不递归进子目录，避免与以上重复）；
//   - 只接受 .wav/.flac/.mp3/.m4a/.aac/.ogg/.wma（扩展名经 path_extension 归一为小写，大小写不敏感）；
//   - 按 write_time 降序（既有 std::sort 口径）；stop 请求后返回已收集项（扫描循环内提前返回）。
std::vector<ResultItem> scan_results(const std::string& directory, std::stop_token stop = {},
                                     const AudioProbe& probe = {});

// —— R17：产物登记表纯规则（不依赖推理栈，可离线测试）——
// 规范化路径身份：绝对化 + weakly_canonical + Windows Unicode 大小写折叠（UTF-8 往返，中文路径安全）。
// 仅用于「同一文件」判定，不读取文件内容。
std::string result_identity(std::string_view path);

// 用当前文件快照更新登记项，保留任务来源，剔除已删除或不可读的文件。
void refresh_registered_results(std::vector<ResultItem>& items, std::stop_token stop = {},
                                const AudioProbe& probe = {});

// 把 extra 合并进 target：按 result_identity 去重（target 优先），并按 write_time 降序稳定排序。
// 用于「登记批次产物 ∪ 目录扫描」的合并，避免每次重扫丢掉自定义目录/递归子目录的产物。
void merge_result_items(std::vector<ResultItem>& target, const std::vector<ResultItem>& extra);

// 选中项是否仍在结果集（含登记表）中；重扫找不到文件时据此保留仍有效的选择。
bool contains_result_path(std::span<const ResultItem> items, std::string_view path);

} // namespace voc::workflows::assets
