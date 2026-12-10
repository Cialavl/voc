#include "rvc/api/server.hpp"

#include "params.hpp"
#include "service.hpp"

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/http.hpp>
#include <boost/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <print>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <windows.h>

namespace rvc::api {
namespace {

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace json = boost::json;
namespace fs = std::filesystem;
using tcp = asio::ip::tcp;
using Clock = std::chrono::steady_clock;

// ============================================================================
// 小工具
// ============================================================================

std::string lower_copy(std::string_view text) {
    std::string result(text);
    for (char& ch : result) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return result;
}

fs::path path_from_utf8(std::string text) {
    return fs::path(
        std::u8string(reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

std::string now_text() {
    const auto seconds = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
    localtime_s(&local, &seconds);
    return std::format("{:04d}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}", local.tm_year + 1900,
                       local.tm_mon + 1, local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec);
}

void log_line(std::string_view message) {
    std::println("[rvc_api] {} {}", now_text(), message);
}

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string decode_query(std::string_view text) {
    std::string decoded;
    decoded.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%') {
            unsigned byte = 0;
            if (i + 2 >= text.size()) throw std::invalid_argument("query 编码无效");
            const auto* end = text.data() + i + 3;
            const auto parsed = std::from_chars(text.data() + i + 1, end, byte, 16);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                throw std::invalid_argument("query 编码无效");
            }
            decoded.push_back(static_cast<char>(byte));
            i += 2;
        } else {
            decoded.push_back(text[i] == '+' ? ' ' : text[i]);
        }
    }
    return decoded;
}

json::object query_params(std::string_view query) {
    json::object params;
    while (!query.empty()) {
        const auto end = query.find('&');
        const auto field = query.substr(0, end);
        const auto equal = field.find('=');
        if (equal != std::string_view::npos) {
            params[decode_query(field.substr(0, equal))] =
                json::value(decode_query(field.substr(equal + 1)));
        }
        if (end == std::string_view::npos) break;
        query.remove_prefix(end + 1);
    }
    return params;
}

void respond(tcp::socket& socket, unsigned version, int status_code, std::string_view content_type,
             std::string body,
             const std::vector<std::pair<std::string, std::string>>& headers = {}) {
    http::response<http::string_body> response{static_cast<http::status>(status_code), version};
    response.set(http::field::content_type, content_type);
    response.set(http::field::server, std::string(service_name) + "/" + std::string(service_version));
    for (const auto& [name, value] : headers) response.set(name, value);
    response.keep_alive(false);
    response.body() = std::move(body);
    response.prepare_payload();
    http::write(socket, response);
}

void respond_json(tcp::socket& socket, unsigned version, int status, std::string_view message,
                  const std::vector<std::pair<std::string, std::string>>& headers = {}) {
    respond(socket, version, status, "application/json; charset=utf-8",
            json::serialize(json::object{{"message", message}}), headers);
}

// ============================================================================
// multipart/form-data 解析（仅内存，体积上限由 body_limit 保证）
// ============================================================================

struct MultipartPart {
    std::string name;
    std::string filename;
    std::string headers;
    std::string data;
};

std::optional<std::string> multipart_boundary(std::string_view content_type) {
    const auto lower = lower_copy(content_type);
    if (lower.find("multipart/form-data") == std::string::npos) return std::nullopt;
    auto position = lower.find("boundary=");
    if (position == std::string::npos) return std::nullopt;
    position += 9;
    if (position >= content_type.size()) return std::nullopt;
    std::string boundary;
    if (content_type[position] == '"') {
        const auto end = content_type.find('"', position + 1);
        if (end == std::string_view::npos) return std::nullopt;
        boundary = std::string(content_type.substr(position + 1, end - position - 1));
    } else {
        const auto end = content_type.find_first_of("; \t", position);
        boundary = std::string(content_type.substr(
            position, end == std::string_view::npos ? std::string_view::npos : end - position));
    }
    if (boundary.empty()) return std::nullopt;
    return boundary;
}

std::string part_attribute(std::string_view headers, std::string_view attribute) {
    const auto lower = lower_copy(headers);
    const auto key = lower_copy(attribute);
    auto position = lower.find(key);
    while (position != std::string::npos) {
        if (position == 0 || lower[position - 1] == ' ' || lower[position - 1] == ';' ||
            lower[position - 1] == '\t') {
            position += key.size();
            if (position < lower.size() && lower[position] == '=') {
                ++position;
                if (position < lower.size() && lower[position] == '"') {
                    const auto end = lower.find('"', position + 1);
                    if (end == std::string::npos) return {};
                    return std::string(headers.substr(position + 1, end - position - 1));
                }
                const auto end = lower.find_first_of("; \t\r\n", position);
                return std::string(headers.substr(
                    position, end == std::string::npos ? std::string::npos : end - position));
            }
        }
        position = lower.find(key, position + 1);
    }
    return {};
}

std::vector<MultipartPart> parse_multipart(std::string_view body, std::string_view boundary) {
    if (boundary.empty()) throw std::invalid_argument("multipart 缺少 boundary");
    const std::string delimiter = "--" + std::string(boundary);
    std::vector<MultipartPart> parts;
    auto position = body.find(delimiter);
    if (position == std::string_view::npos) {
        throw std::invalid_argument("multipart body 缺少起始 boundary");
    }
    position += delimiter.size();
    while (true) {
        if (position + 2 <= body.size() && body.substr(position, 2) == "--") break;  // 结束
        if (position + 2 > body.size() || body.substr(position, 2) != "\r\n") {
            throw std::invalid_argument("multipart 分隔符格式错误（需要 CRLF）");
        }
        position += 2;
        const auto header_end = body.find("\r\n\r\n", position);
        if (header_end == std::string_view::npos) {
            throw std::invalid_argument("multipart part 缺少头部结束");
        }
        MultipartPart part;
        part.headers = std::string(body.substr(position, header_end - position));
        const auto data_start = header_end + 4;
        const auto data_end = body.find("\r\n" + delimiter, data_start);
        if (data_end == std::string_view::npos) {
            throw std::invalid_argument("multipart part 缺少结束 boundary");
        }
        part.data = std::string(body.substr(data_start, data_end - data_start));
        part.name = part_attribute(part.headers, "name");
        part.filename = part_attribute(part.headers, "filename");
        if (part.name.empty()) throw std::invalid_argument("multipart part 缺少 name");
        parts.push_back(std::move(part));
        if (parts.size() > 64) throw std::invalid_argument("multipart part 数量超过上限（64）");
        position = data_end + 2 + delimiter.size();
    }
    return parts;
}

/// 上传临时文件 RAII（server 侧拥有；请求结束删除）。
class UploadFile {
 public:
    UploadFile() = default;
    explicit UploadFile(fs::path path) : path_(std::move(path)) {}
    ~UploadFile() { reset(); }
    UploadFile(const UploadFile&) = delete;
    UploadFile& operator=(const UploadFile&) = delete;
    UploadFile(UploadFile&& other) noexcept : path_(std::move(other.path_)) { other.path_.clear(); }
    UploadFile& operator=(UploadFile&& other) noexcept {
        if (this != &other) {
            reset();
            path_ = std::move(other.path_);
            other.path_.clear();
        }
        return *this;
    }
    [[nodiscard]] const fs::path& path() const noexcept { return path_; }
    [[nodiscard]] bool empty() const noexcept { return path_.empty(); }
    void reset() {
        if (path_.empty()) return;
        std::error_code ignored;
        fs::remove(path_, ignored);
        path_.clear();
    }

 private:
    fs::path path_;
};

std::string sanitized_extension(const std::string& filename) {
    const std::string extension = fs::path(filename).extension().string();
    if (extension.empty()) return ".wav";
    std::string cleaned = ".";
    for (char ch : extension.substr(1)) {
        if (std::isalnum(static_cast<unsigned char>(ch)) && cleaned.size() < 10) {
            cleaned.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    return cleaned.size() > 1 ? cleaned : ".wav";
}

UploadFile save_upload(const std::string& data, const std::string& filename) {
    if (data.empty()) throw std::invalid_argument("上传音频内容为空");
    std::error_code error;
    fs::path directory = fs::temp_directory_path(error);
    if (error || directory.empty()) directory = fs::current_path();
    static std::atomic<std::uint64_t> counter{0};
    std::random_device device;
    const auto path = directory / std::format("rvc_api_upload_{:08x}_{:08x}{}", device(),
                                              static_cast<std::uint32_t>(counter.fetch_add(1)),
                                              sanitized_extension(filename));
    std::ofstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("无法创建上传临时文件：" + path.string());
    stream.write(data.data(), static_cast<std::streamsize>(data.size()));
    stream.close();
    if (!stream) throw std::runtime_error("写入上传临时文件失败：" + path.string());
    return UploadFile(path);
}

// ============================================================================
// 路由表
// ============================================================================

struct RouteRule {
    std::string_view route;
    bool get;
    bool post;
};

constexpr RouteRule kRoutes[] = {
    {"/health", true, false},        {"/info", true, false},
    {"/models", true, true},         {"/set_model", true, true},
    {"/set_index", true, true},      {"/unload", true, true},
    {"/convert", true, true},        {"/convert_batch", true, true},
    {"/merge", true, true},          {"/extract-small", true, true},
    {"/extract_small", true, true},  {"/show-info", true, true},
    {"/show_info", true, true},      {"/change-info", true, true},
    {"/change_info", true, true},    {"/separate", true, true},
    {"/train_preprocess", false, true},
    {"/train_extract_f0_feature", false, true},
    {"/train_start", false, true},   {"/train_start_all", false, true},
    {"/multispeaker_manifest_submit", false, true},
    {"/train_status", true, false},  {"/train_cancel", false, true},
    {"/control", true, true},
};

const RouteRule* find_route(std::string_view route) {
    for (const auto& rule : kRoutes) {
        if (rule.route == route) return &rule;
    }
    return nullptr;
}

// ============================================================================
// 单连接处理（单线程串行）
// ============================================================================

void handle_connection(tcp::socket& socket, Service& service, const ServerOptions& options) {
    beast::flat_buffer buffer;
    http::request_parser<http::string_body> parser;
    parser.body_limit(options.max_body_bytes);
    boost::system::error_code read_error;
    http::read(socket, buffer, parser, read_error);
    if (read_error == http::error::body_limit) {
        respond_json(socket, 11, 413,
                     std::format("请求体超过上限 {} 字节（可用 --max-body-mb 调整）",
                                 options.max_body_bytes));
        return;
    }
    if (read_error) return;  // 连接中断 / 客户端提前关闭
    const auto& request = parser.get();
    const auto version = request.version();
    const std::string target(request.target());
    const auto separator = target.find('?');
    const std::string route = target.substr(0, separator);
    const std::string_view query =
        separator == std::string::npos ? std::string_view{} : std::string_view(target).substr(separator + 1);
    const auto method = request.method();
    if (method != http::verb::get && method != http::verb::post) {
        respond_json(socket, version, 405, "只支持 GET / POST", {{"Allow", "GET, POST"}});
        return;
    }
    const bool is_get = method == http::verb::get;
    if (const auto* rule = find_route(route); rule != nullptr) {
        const bool allowed = is_get ? rule->get : rule->post;
        if (!allowed) {
            respond_json(socket, version, 405,
                         std::format("{} 不支持 {} 方法", route, is_get ? "GET" : "POST"),
                         {{"Allow", is_get ? "POST" : "GET"}});
            return;
        }
    }
    const auto started = Clock::now();
    try {
        json::object params = query_params(query);
        UploadFile upload;
        if (!is_get && !request.body().empty()) {
            const std::string content_type(request[http::field::content_type]);
            const auto boundary = multipart_boundary(content_type);
            if (boundary.has_value()) {
                const auto parts = parse_multipart(request.body(), *boundary);
                for (const auto& part : parts) {
                    if (!part.filename.empty() || part.name == "file" || part.name == "audio") {
                        if (!upload.empty()) throw HttpError(400, "一次请求只支持一个上传文件");
                        upload = save_upload(part.data,
                                             part.filename.empty() ? "input.wav" : part.filename);
                    } else {
                        params[part.name] = json::value(part.data);
                    }
                }
            } else if (content_type.empty() ||
                       lower_copy(content_type).find("application/json") != std::string::npos) {
                boost::system::error_code parse_error;
                const auto payload = json::parse(request.body(), parse_error);
                if (parse_error || !payload.is_object()) {
                    throw HttpError(400, "请求体不是合法 JSON 对象");
                }
                for (const auto& [key, value] : payload.as_object()) {
                    params[std::string(key)] = value;
                }
            } else {
                throw HttpError(415, "POST 只支持 application/json 或 multipart/form-data");
            }
        }
        const std::optional<fs::path> uploaded_path =
            upload.empty() ? std::nullopt : std::optional<fs::path>(upload.path());
        const auto response = service.handle(is_get ? "GET" : "POST", route, params, uploaded_path);
        respond(socket, version, response.status, response.content_type, response.body,
                response.headers);
        log_line(std::format("{} {} -> {}（{:.0f} ms）", is_get ? "GET" : "POST", route,
                             response.status, ms_since(started)));
    } catch (const HttpError& error) {
        respond_json(socket, version, error.status(), error.what());
        log_line(std::format("{} {} -> {}（{:.0f} ms）：{}", is_get ? "GET" : "POST", route,
                             error.status(), ms_since(started), error.what()));
    } catch (const boost::system::system_error&) {
        throw;  // 连接断开：交给调用方关闭 socket
    } catch (const std::exception& error) {
        respond_json(socket, version, 500, error.what());
        log_line(std::format("{} {} -> 500（{:.0f} ms）：{}", is_get ? "GET" : "POST", route,
                             ms_since(started), error.what()));
    }
}

// ============================================================================
// 进程重启（与 gsv_api_v2 /control?command=restart 同语义：原命令行重启）
// ============================================================================

void restart_process() {
    std::wstring executable(32768, L'\0');
    const DWORD length =
        GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
    if (length == 0 || length == executable.size()) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "GetModuleFileNameW");
    }
    executable.resize(length);
    std::wstring command_line = GetCommandLineW();
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(executable.c_str(), command_line.data(), nullptr, nullptr, TRUE, 0, nullptr,
                        nullptr, &startup, &process)) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "CreateProcessW");
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
}

}  // namespace

// ============================================================================
// 命令行
// ============================================================================

std::string usage_text() {
    return
        "rvc_api —— RVC 原生 HTTP API（官方 WebUI api_name 的可编程等价入口）\n"
        "\n"
        "用法：rvc_api [--host 127.0.0.1] [--port 9890] [--rvc-root <RVC包根>]\n"
        "              [--models-dir <目录>] [--index-root <目录>] [--hubert-dir <目录>]\n"
        "              [--rmvpe <rmvpe.pt>] [--fcpe <fcpe.pt>] [--pymss-models <目录>]\n"
        "              [--model <默认模型.pth>] [--index <默认索引.index>]\n"
        "              [--device cpu|cuda[:N]|dml[:N]] [--onnx-dir <dir>] [--fp16 auto|on|off]\n"
        "              [--max-body-mb 64] [--help]\n"
        "\n"
        "默认路径由 --rvc-root 推导（默认当前目录）：\n"
        "  models   <root>/assets/weights      hubert  <root>/assets/hubert_base\n"
        "  rmvpe    <root>/assets/rmvpe/rmvpe.pt   fcpe  <root>/assets/fcpe/fcpe.pt\n"
        "  pymss    <root>/assets/pymss_weights\n"
        "\n"
        "端点：\n"
        "  GET  /health              服务状态\n"
        "  GET  /info                版本/设备/默认模型与索引/引擎状态/端点清单\n"
        "  GET  /models[?dir=&refresh=1]  扫描 .pth（官方 infer_refresh），按模型名自动匹配索引\n"
        "  GET|POST /set_model       {model, index?}（官方 infer_change_voice 语义）\n"
        "  GET|POST /set_index       {index}（空字符串 = 自动匹配；官方索引切换语义）\n"
        "  GET|POST /unload          卸载引擎会话（官方 infer_clean）\n"
        "  GET|POST /convert         JSON（本地 input 路径）或 multipart 上传；返回音频或保存到 output\n"
        "  GET|POST /convert_batch   {input 目录|inputs[], out_dir, recursive, overwrite, ...}\n"
        "  GET|POST /merge           {model_a, model_b, out, alpha?, version?, sr?, f0?, info?, force?}\n"
        "  GET|POST /extract-small   {model, out, version?, sr?, f0?, info?, half?, force?}\n"
        "  GET|POST /show-info       {model}（官方 ckpt_show）\n"
        "  GET|POST /change-info     {model, info, out?, force?}（官方 ckpt_modify）\n"
        "  POST /separate            {preset, input, out_dir|primary|secondary, models_dir?, format?, ...}\n"
#ifdef RVC_API_WITH_TRAIN
        "  POST /train_preprocess   {experiment|dataset_dir, input_dir|speaker_root|speaker_manifest, sample_rate}\n"
        "  POST /train_extract_f0_feature {experiment|dataset_dir, f0_method?, version?, device?}\n"
        "  POST /train_start        {experiment|dataset_dir, base_model, epochs?, output_model?}\n"
        "  POST /train_start_all    {预处理参数, 特征参数, 训练参数}\n"
        "  POST /multispeaker_manifest_submit {experiment|dataset_dir, rows[]}\n"
        "  GET  /train_status?id=N  POST /train_cancel {id}\n"
#endif
        "  GET  /control?cmd=exit|restart\n"
        "\n"
        "示例（PowerShell）：\n"
        "  rvc_api --rvc-root C:\\RVC --models-dir C:\\RVC\\assets\\weights --device cpu\n"
        "  Invoke-RestMethod http://127.0.0.1:9890/health\n"
        "  Invoke-RestMethod http://127.0.0.1:9890/convert -Method Post -ContentType application/json -Body '{\"model\":\"C:/RVC/assets/weights/a.pth\",\"input\":\"in.wav\",\"output\":\"out.wav\",\"seed\":42}'\n";
}

ParseResult parse_options(std::span<const std::string> args) {
    ParseResult result;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& key = args[i];
        if (key == "--help" || key == "-h") {
            result.show_help = true;
            return result;
        }
        const auto value = [&]() -> std::string {
            if (i + 1 >= args.size()) throw std::invalid_argument("缺少参数值：" + key);
            return args[++i];
        };
        if (key == "--host") {
            result.options.host = value();
        } else if (key == "--port") {
            const auto text = value();
            int port = 0;
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), port);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || port < 1 ||
                port > 65535) {
                throw std::invalid_argument("--port 必须是 1..65535（收到 " + text + "）");
            }
            result.options.port = port;
        } else if (key == "--rvc-root") {
            result.options.rvc_root = path_from_utf8(value());
        } else if (key == "--models-dir") {
            result.options.models_dir = path_from_utf8(value());
        } else if (key == "--index-root") {
            result.options.index_root = path_from_utf8(value());
        } else if (key == "--hubert-dir") {
            result.options.hubert_dir = path_from_utf8(value());
        } else if (key == "--rmvpe") {
            result.options.rmvpe_path = path_from_utf8(value());
        } else if (key == "--fcpe") {
            result.options.fcpe_path = path_from_utf8(value());
        } else if (key == "--onnx-dir") {
            result.options.onnx_dir = path_from_utf8(value());
        } else if (key == "--pymss-models") {
            result.options.pymss_models = path_from_utf8(value());
        } else if (key == "--model") {
            result.options.model = path_from_utf8(value());
        } else if (key == "--index") {
            result.options.index = path_from_utf8(value());
        } else if (key == "--device") {
            result.options.device = value();
        } else if (key == "--fp16" || key == "--half-precision") {
            result.options.precision = value();
        } else if (key == "--max-body-mb") {
            const auto text = value();
            int megabytes = 0;
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), megabytes);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
                megabytes < 1 || megabytes > 4096) {
                throw std::invalid_argument("--max-body-mb 必须是 1..4096（收到 " + text + "）");
            }
            result.options.max_body_bytes = static_cast<std::size_t>(megabytes) * 1024 * 1024;
        } else {
            throw std::invalid_argument("未知参数：" + key + "（--help 查看用法）");
        }
    }
    return result;
}

int run_server(const ServerOptions& options) {
    Service service(options);
    asio::io_context io;
    tcp::acceptor acceptor(io);
    std::string host = options.host;
    if (host.empty() || host == "any" || host == "*") host = "0.0.0.0";
    if (lower_copy(host) == "localhost") host = "127.0.0.1";
    boost::system::error_code address_error;
    const auto address = asio::ip::make_address(host, address_error);
    if (address_error) {
        throw std::invalid_argument("--host 不是有效 IP 地址：" + host +
                                    "（用 127.0.0.1 / 0.0.0.0）");
    }
    const tcp::endpoint endpoint(address, static_cast<unsigned short>(options.port));
    acceptor.open(endpoint.protocol());
    acceptor.set_option(asio::socket_base::reuse_address(true));
    acceptor.bind(endpoint);
    acceptor.listen(asio::socket_base::max_listen_connections);
    log_line(std::format("{} {} 监听 http://{}:{}", service_name, service_version, host,
                         options.port));
    std::println("rvc_api listening on http://{}:{}", host, options.port);
    const auto started = Clock::now();
    int handled = 0;
    while (!service.exit_requested() && !service.restart_requested()) {
        tcp::socket socket(io);
        boost::system::error_code accept_error;
        acceptor.accept(socket, accept_error);
        if (accept_error) {
            if (service.exit_requested() || service.restart_requested()) break;
            log_line(std::format("accept 失败：{}", accept_error.message()));
            continue;
        }
        try {
            handle_connection(socket, service, options);
        } catch (const boost::system::system_error& error) {
            log_line(std::format("连接结束：{}", error.what()));
        }
        boost::system::error_code ignored;
        socket.shutdown(tcp::socket::shutdown_send, ignored);
        ++handled;
    }
    acceptor.close();
    log_line(std::format("服务退出：处理 {} 个请求，运行 {:.1f}s", handled,
                         std::chrono::duration<double>(Clock::now() - started).count()));
    if (service.restart_requested()) {
        log_line("按原命令行重启进程");
        restart_process();
    }
    return 0;
}

}  // namespace rvc::api
