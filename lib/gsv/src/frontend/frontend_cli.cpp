#include "frontend/frontend_cli.hpp"

#include <cstdio>
#include <fstream>
#include <optional>
#include <print>
#include <sstream>
#include <string>
#include <vector>

#include "frontend/frontend.hpp"

namespace gsv::frontend {
namespace {

// path(u8string) -> 便于打印的 std::string（MSVC 的 u8string 是 char8_t，不能直接 format）
std::string path_text(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string to_hex(std::string_view text) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() * 2);
    for (const unsigned char ch : text) {
        out.push_back(kDigits[ch >> 4]);
        out.push_back(kDigits[ch & 0x0F]);
    }
    return out;
}

std::string join_i32(const std::vector<std::int32_t>& values) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += std::to_string(values[i]);
    }
    return out;
}

std::string unescape(std::string_view line) {
    std::string out;
    out.reserve(line.size());
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '\\' && i + 1 < line.size()) {
            const char next = line[++i];
            switch (next) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case '\\': out.push_back('\\'); break;
                default: out.push_back(next); break;
            }
        } else {
            out.push_back(line[i]);
        }
    }
    return out;
}

std::vector<std::string> read_cases(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<std::string> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        cases.push_back(unescape(line));
    }
    return cases;
}

void print_segment(const Segment& seg) {
    std::printf("SEG|%d|%s|%s|%s|%s\n", seg.is_zh ? 1 : 0, to_hex(seg.norm_text).c_str(),
                join_i32(seg.phones).c_str(), join_i32(seg.word2ph).c_str(), join_i32(seg.input_ids).c_str());
}

}  // namespace

int run_frontend_dump(const FrontendDumpOptions& options) {
    if (!std::filesystem::exists(options.cases_path)) {
        std::println(stderr, "[error] cases file not found: {}", path_text(options.cases_path));
        return 2;
    }
    Frontend frontend;
    Options opts;
    opts.data_dir = options.data_dir;
    if (auto err = Frontend::create(std::move(opts), &frontend)) {
        std::println(stderr, "[error] frontend init failed: {} ({})", err->code, err->message);
        return 2;
    }
    const Lang lang = options.language;
    const auto cases = read_cases(options.cases_path);
    std::printf("CASES|%zu\n", cases.size());
    for (std::size_t i = 0; i < cases.size(); ++i) {
        std::printf("CASE|%zu\n", i);
        if (!options.preprocess_mode) {
            Chunk chunk;
            if (auto err = frontend.process(cases[i], lang, &chunk)) {
                std::printf("ERR|%s|%s\n", err->code.c_str(), to_hex(err->message).c_str());
                continue;
            }
            std::printf("NORM|%s\nPHONES|%s\n", to_hex(chunk.norm_text).c_str(), join_i32(chunk.phones).c_str());
            for (const Segment& seg : chunk.segments) {
                print_segment(seg);
            }
        } else {
            std::vector<Chunk> chunks;
            if (auto err = frontend.preprocess(cases[i], lang, options.method, &chunks)) {
                std::printf("ERR|%s|%s\n", err->code.c_str(), to_hex(err->message).c_str());
                continue;
            }
            for (const Chunk& chunk : chunks) {
                std::printf("CHUNK|%s|%s\n", to_hex(chunk.norm_text).c_str(), join_i32(chunk.phones).c_str());
                for (const Segment& seg : chunk.segments) {
                    print_segment(seg);
                }
            }
        }
    }
    std::fflush(stdout);
    return 0;
}

}  // namespace gsv::frontend
