// rvc_api.exe 入口：UTF-8 控制台 + 宽字符命令行转 UTF-8 后交给 rvc::api::run_server。
//
// 构建产物：out/bin/rvc_api.exe（与 voc / rvc_cli / rvc_worker / gsv_api_v2 同目录）。
#include "rvc/api/server.hpp"

#include <cstdio>
#include <cwchar>
#include <exception>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include <windows.h>

namespace {

void init_console() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
}

std::string utf8_from_wide(const wchar_t* text, std::size_t length) {
    if (length == 0) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(length), nullptr, 0,
                                         nullptr, nullptr);
    if (size <= 0) return {};
    std::string result(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(length), result.data(), size, nullptr,
                        nullptr);
    return result;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    init_console();
    try {
        std::vector<std::string> args;
        args.reserve(argc > 0 ? static_cast<std::size_t>(argc - 1) : 0);
        for (int i = 1; i < argc; ++i) {
            args.push_back(utf8_from_wide(argv[i], std::wcslen(argv[i])));
        }
        const auto parsed = rvc::api::parse_options(args);
        if (parsed.show_help) {
            std::print("{}", rvc::api::usage_text());
            return 0;
        }
        return rvc::api::run_server(parsed.options);
    } catch (const std::invalid_argument& error) {
        std::println(stderr, "[rvc_api] 参数错误：{}", error.what());
        std::print(stderr, "{}", rvc::api::usage_text());
        return 2;
    } catch (const std::exception& error) {
        std::println(stderr, "[rvc_api] 启动失败：{}", error.what());
        return 1;
    }
}
