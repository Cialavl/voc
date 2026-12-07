#pragma once
// rvc_api 的业务状态机：持有启动参数、默认模型/索引、单槽引擎缓存，
// 把各端点参数转换成 rvc 库调用并返回 HTTP 响应（JSON 或音频字节流）。
//
// 设计约束：
//   * 服务是单线程 accept + 请求串行执行（与 gsv_api_v2 一致），内部另加互斥锁
//     保护状态，保证即使将来并发接入也不会同时改模型/索引；
//   * torch / rvc 模型类型不出现在这个头里（pimpl），server.cpp 只依赖纯 HTTP 类型；
//   * 所有校验失败抛 HttpError（见 params.hpp），server.cpp 统一转 400/500 JSON。
#include "rvc/api/server.hpp"

#include <boost/json.hpp>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rvc::api {

/// 一次 HTTP 响应的全部内容（body 可以是 JSON 文本，也可以是音频字节）。
struct ApiResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;
};

class Service {
 public:
    explicit Service(ServerOptions options);
    ~Service();

    Service(const Service&) = delete;
    Service& operator=(const Service&) = delete;

    /// 处理一次请求。method = "GET" / "POST"；route 不含 query；params 为 query+body 合并结果；
    /// uploaded_file 非空时表示 multipart 上传的音频临时文件（响应结束后由 server 删除）。
    ApiResponse handle(std::string_view method, std::string_view route,
                       const boost::json::object& params,
                       const std::optional<std::filesystem::path>& uploaded_file);

    [[nodiscard]] bool exit_requested() const noexcept;
    [[nodiscard]] bool restart_requested() const noexcept;
    [[nodiscard]] const ServerOptions& options() const noexcept;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::api
