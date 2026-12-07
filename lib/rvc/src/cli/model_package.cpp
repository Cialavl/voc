#include "cli/model_package.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/index/index.hpp"
#include "rvc/io/checkpoint.hpp"

#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
#ifdef RVC_CLI_MINIZ
#include <miniz.h>
#ifdef _WIN32
#include <windows.h>
#endif
#endif

namespace fs = std::filesystem;
namespace {
#ifdef RVC_CLI_MINIZ
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
File open_archive_file(const fs::path& path, bool writing) {
#ifdef _WIN32
    FILE* stream = _wfopen(path.c_str(), writing ? L"wbx" : L"rb");
#else
    FILE* stream = std::fopen(path.c_str(), writing ? "wbx" : "rb");
#endif
    if (!stream) throw std::runtime_error("无法打开打包文件");
    return File(stream, std::fclose);
}

struct TemporaryPackage {
    fs::path path;
    ~TemporaryPackage() { std::error_code ignored; fs::remove(path, ignored); }
};

void write_package(const fs::path& output, const std::vector<fs::path>& files) {
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    auto tmp_path = output;
    tmp_path += std::format(".tmp.{}.{}", std::random_device{}(), std::random_device{}());
    auto destination = open_archive_file(tmp_path, true);
    TemporaryPackage temporary{tmp_path};
    try {
        mz_zip_archive zip{};
        if (!mz_zip_writer_init_cfile(&zip, destination.get(), 0)) throw std::runtime_error("无法创建 ZIP");
        struct EndWriter {
            mz_zip_archive* archive;
            ~EndWriter() { mz_zip_writer_end(archive); }
        } end{&zip};
        for (const auto& input : files) {
            auto stream = open_archive_file(input, false);
            auto name = input.filename().u8string();
            if (!mz_zip_writer_add_cfile(&zip, reinterpret_cast<const char*>(name.c_str()), stream.get(),
                    fs::file_size(input), nullptr, nullptr, 0, MZ_NO_COMPRESSION, nullptr, 0, nullptr, 0))
                throw std::runtime_error("ZIP 写入失败");
        }
        if (!mz_zip_writer_finalize_archive(&zip)) throw std::runtime_error("无法完成 ZIP 目录");
    } catch (...) {
        destination.reset();
        throw;
    }
    if (std::fclose(destination.release()) != 0) throw std::runtime_error("ZIP 文件写入失败");
#ifdef _WIN32
    if (!MoveFileExW(tmp_path.c_str(), output.c_str(), MOVEFILE_WRITE_THROUGH))
        throw std::system_error(GetLastError(), std::system_category(), "publish ZIP");
#else
    fs::create_hard_link(tmp_path, output);
#endif
}
#endif
}

int run_model_package(std::span<const std::string> args) try {
    const auto usage = "rvc_cli package-model --model <音色.pth> [--index <added.index> ...] [--out <分享.zip>]";
    fs::path model, output;
    std::vector<fs::path> indexes;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& flag = args[i];
        if (flag == "--help" || flag == "-h") { std::println("{}", usage); return 0; }
        if (++i == args.size()) throw std::invalid_argument(usage);
        auto value = rvc::core::utf8_path(args[i]);
        if (flag == "--model") model = std::move(value);
        else if (flag == "--out") output = std::move(value);
        else if (flag == "--index") indexes.push_back(std::move(value));
        else throw std::invalid_argument(usage);
    }
    if (model.empty()) throw std::invalid_argument(usage);
    if (output.empty()) { output = model; output.replace_extension(".zip"); }
    if (fs::exists(output)) throw std::invalid_argument("目标已存在，请指定新的 ZIP 路径");
#ifdef RVC_CLI_MINIZ
    {
        const auto checkpoint = rvc::io::load_checkpoint_value(model);
        if (!checkpoint) throw std::runtime_error(checkpoint.error());
        if (!checkpoint->is_dict() || !checkpoint->find("weight") || !checkpoint->find("config"))
            throw std::invalid_argument("请选择已导出的推理音色；训练检查点可先用 extract-small 提取");
    }
    std::set<fs::path> names{model.filename()};
    std::vector<fs::path> entries{model};
    for (const auto& index : indexes) {
        if (!names.insert(index.filename()).second) throw std::invalid_argument("ZIP 中文件名重复");
        const auto loaded = rvc::index::FaissIndex::load(index);
        if (!loaded) throw std::runtime_error(loaded.error());
        if ((*loaded)->count() == 0) throw std::invalid_argument("索引没有特征向量，请选择 added 索引");
        entries.push_back(index);
    }
    write_package(output, entries);
    std::println("已打包音色和 {} 个索引", indexes.size());
    return 0;
#else
    throw std::runtime_error("打包模型需要构建时提供 LibTorch 的 miniz 头文件");
#endif
} catch (const std::invalid_argument& error) {
    std::println(stderr, "打包参数错误：{}", error.what());
    return 2;
} catch (const std::exception& error) {
    std::println(stderr, "打包失败：{}", error.what());
    return 1;
}
