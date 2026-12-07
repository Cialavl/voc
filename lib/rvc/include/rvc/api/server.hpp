#pragma once
// RVC 原生 HTTP API（rvc_api.exe）公共入口。
//
// 目标：把官方 RVC WebUI（commit 81eed5e）用 Gradio api_name 暴露的功能面，做成
// 可脚本化的 REST 入口（对齐台账 §0 验收口径：官方入口核对 + C++ 实现 + 实跑证据）。
// 与 gsv_cpp 的 gsv_api_v2 保持同样的服务形态：单线程 accept、请求串行执行、
// 进程内一致的状态（默认模型/索引），/control 支持 exit 与「原命令行重启」。
//
// 依赖：Boost.Beast / Boost.Asio（HTTP，header-only）+ Boost.JSON；音频解码/编码、
// 模型加载、推理与模型工具全部复用 rvc 静态库（不重复实现）。
//
// 端点速览（详见 code/lib/rvc/README.md「原生 HTTP API」）：
//   GET  /health
//   GET  /info
//   GET  /models[?dir=&refresh=1]
//   GET|POST /set_model   {model, index?}
//   GET|POST /set_index   {index}
//   GET|POST /unload
//   POST /convert         JSON 或 multipart/form-data（文件上传）；GET 也可（路径模式）
//   GET|POST /convert_batch  {input|inputs[], out_dir, recursive, overwrite, ...推理参数}
//   GET|POST /merge          {model_a, model_b, out, alpha?, version?, sr?, f0?, info?, force?}
//   GET|POST /extract-small  {model, out, version?, sr?, f0?, info?, half?, force?}
//   GET|POST /show-info      {model}
//   GET|POST /change-info    {model, info, out?, force?}
//   POST /separate           {preset, input, out_dir|primary|secondary, models_dir?, format?, ...}
//   GET  /control?cmd=restart|exit

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace rvc::api {

/// 服务名（GET /health、启动日志）。
inline constexpr std::string_view service_name = "rvc_api";
/// 服务版本（GET /health、/info；与 rvc 库版本独立）。
inline constexpr std::string_view service_version = "1.0.0";

/// 启动参数（命令行 --help；字段默认值即默认行为）。
struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 9890;

    /// RVC 包根（assets/ 与 logs/ 的父目录）；空 = 当前工作目录。
    std::filesystem::path rvc_root;
    /// 模型目录（GET /models 扫描、默认模型约定目录）；空 = <rvc_root>/assets/weights。
    std::filesystem::path models_dir;
    /// 自动匹配索引的搜索根（覆盖官方默认 assets/indices + logs）；空 = 官方默认根 + 模型目录。
    std::filesystem::path index_root;
    /// HuBERT 目录；空 = <rvc_root>/assets/hubert_base。
    std::filesystem::path hubert_dir;
    /// RMVPE 权重；空 = <rvc_root>/assets/rmvpe/rmvpe.pt。
    std::filesystem::path rmvpe_path;
    /// FCPE 图；空 = <rvc_root>/assets/fcpe/fcpe.pt。
    std::filesystem::path fcpe_path;
    /// DirectML 图目录。空值使用 rvc_root/assets/onnx。
    std::filesystem::path onnx_dir;
    /// PyMSS 权重目录；空 = <rvc_root>/assets/pymss_weights。
    std::filesystem::path pymss_models;

    /// 默认模型（/convert 省略 model 时使用）；空 = 未设置（请求必须带 model）。
    std::filesystem::path model;
    /// 默认索引（/convert 省略 index 时优先使用）；空 = 按官方 get_index_path_from_model 自动匹配。
    std::filesystem::path index;

    /// 默认推理设备：cpu、cuda[:N] 或 dml[:N]。
    std::string device = "cpu";
    /// 默认精度三态 auto / on / off；auto = 官方 GPU 规则（configs/config.py:21-44）。
    std::string precision = "auto";

    /// 请求体上限（字节；multipart 音频走内存缓冲）。默认 64 MiB。
    std::size_t max_body_bytes = static_cast<std::size_t>(64) * 1024 * 1024;
};

/// 命令行解析结果。
struct ParseResult {
    bool show_help = false;
    ServerOptions options;
};

/// 解析命令行参数（UTF-8，不含程序名）。未知参数/非法值抛 std::invalid_argument。
/// 出现 --help/-h 时返回 show_help=true（此时 options 无意义）。
ParseResult parse_options(std::span<const std::string> args);

/// --help 输出文本（UTF-8）。
std::string usage_text();

/// 启动并阻塞运行服务；返回进程退出码（/control exit 正常退出返回 0）。
/// 端口占用、监听失败等抛 std::runtime_error。
int run_server(const ServerOptions& options);

}  // namespace rvc::api
