#pragma once
#include "lib/workflows/settings/config.h"
#include <cstdint>
#include <map>
#include <vector>
#include <string>

namespace voc {
struct ModelFileInfo {
    std::string name;        // 文件名
    bool required = true;    // 是否必需
    bool present = false;    // 是否存在
    std::uint64_t bytes = 0; // 文件大小（不存在为 0）
};

// 模型目录扫描结果：文件清单 + dit 包尺寸 + 问题列表
struct ModelStatus {
    bool dir_exists = false;
    std::string dir;
    std::string package; // dit_lt*_pkg 目录名（可能为空）
    int lt = 0;
    int tl = 0;
    bool package_ok = false; // 包尺寸与内编静态模型一致（LT=TL=256）
    std::vector<ModelFileInfo> files;
    std::vector<std::string> issues; // 缺文件 / 包尺寸不符等，可直接展示
    bool ready = false;              // 必需文件与模型包都就位
};

struct ModelCatalog {
    ModelStatus longcat;
    std::vector<ModelFileInfo> longcat_blocks, gsv_blocks, rvc_blocks;
    AppConfig automatic;
    std::map<std::string, std::string> path_state;
    std::string denoise;
    bool gsv_ready = false;
};

ModelCatalog scan_models(const AppConfig &config);
} // namespace voc
