#pragma once

#include <boost/json.hpp>

#include <cstdint>
#include <mutex>
#include <string_view>
#include <thread>

namespace rvc::api {

struct ApiResponse;
struct ServerOptions;
class Params;

class TrainingJobs {
public:
    ApiResponse handle(std::string_view route, const Params& params, const ServerOptions& server);

private:
    std::mutex mutex_;
    std::uint64_t next_id_ = 0;
    boost::json::object status_{{"state", "idle"}};
    std::jthread worker_;
};

}  // namespace rvc::api
