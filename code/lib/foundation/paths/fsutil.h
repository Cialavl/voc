#pragma once
// 路径工具：全部以 UTF-8 string 表示，内部用 Win32 宽字符 API，避免 ANSI 代码页乱码。
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace voc {

// UTF-8 → std::filesystem::path。
// 注意：fs::path(std::string) 会按 ANSI(GBK) 解读，中文路径必须走这个函数。
std::filesystem::path to_path(std::string_view utf8);

std::string exe_directory();
std::string path_join(const std::string& a, const std::string& b);
std::string path_parent(const std::string& p);
std::string path_filename(const std::string& p);
std::string path_stem(const std::string& p);
std::string path_extension(const std::string& p);   // 含点，小写
bool path_exists(const std::string& p);
bool is_directory(const std::string& p);
bool ensure_directory(const std::string& p);

struct DirEntry {
	std::string name;      // 文件名（不含目录）
	std::string path;      // 完整路径
	std::uint64_t size = 0;
	std::int64_t write_time = 0;   // 文件时间（Unix 秒）
	bool directory = false;
};
std::vector<DirEntry> list_directory(const std::string& dir);
std::uint64_t file_size(const std::string& path);

std::string find_workspace_root();

} // namespace voc
