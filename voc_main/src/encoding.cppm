module;
#include <windows.h>
#include <tlhelp32.h>
#include <cctype>
#include <cwctype>
#include <cwchar>
#include <cstdlib>
#include <unordered_map>
#include <boost/locale.hpp>
export module encoding;    


import std.compat;

namespace voc_enc {

// ---- 编码类型 ----
export enum class Encoding {
    Unknown, Utf8, Utf8Bom, Gbk, Big5, ShiftJis,
    Latin1, Utf16Le, Utf16Be, Utf32Le, Utf32Be,
};

export std::string_view to_string(Encoding e) {
    using enum Encoding;
    switch (e) {
        case Utf8:      return "UTF-8";
        case Utf8Bom:   return "UTF-8-BOM";
        case Gbk:       return "GBK";
        case Big5:      return "Big5";
        case ShiftJis:  return "Shift-JIS";
        case Latin1:    return "Latin-1";
        case Utf16Le:   return "UTF-16LE";
        case Utf16Be:   return "UTF-16BE";
        case Utf32Le:   return "UTF-32LE";
        case Utf32Be:   return "UTF-32BE";
        default:        return "Unknown";
    }
}

export int to_codepage(Encoding e) {
    using enum Encoding;
    switch (e) {
        case Utf8: case Utf8Bom: return 65001;
        case Gbk:      return 936;
        case Big5:     return 950;
        case ShiftJis: return 932;
        case Latin1:   return 1252;
        case Utf16Le: case Utf16Be: case Utf32Le: case Utf32Be: return -1;
        default:       return -1;
    }
}

export Encoding from_codepage(int cp) {
    switch (cp) {
        case 65001: return Encoding::Utf8;
        case 936:   return Encoding::Gbk;
        case 950:   return Encoding::Big5;
        case 932:   return Encoding::ShiftJis;
        case 1252:  return Encoding::Latin1;
        default:    return Encoding::Unknown;
    }
}

export bool is_utf8_family(Encoding e) {
    return e == Encoding::Utf8 || e == Encoding::Utf8Bom;
}

// ---- 环境编码检测 ----
export class Environment {
    static int out_cp_cache;
    static int in_cp_cache;
    static int ansi_cp_cache;

public:
    static bool stdout_is_console() {
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode;
        return GetConsoleMode(h, &mode) != 0;
    }
    static bool stdin_is_console() {
        HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
        DWORD mode;
        return GetConsoleMode(h, &mode) != 0;
    }

    // 现代终端（Windows Terminal / pwsh / PowerShell）按 UTF-8 解码，
    // 但 GetConsoleOutputCP 仍返回 936。沿父进程链检测宿主。
    static bool is_modern_terminal() {
        static const bool modern = [] {
            #ifdef _MSC_VER
            char* _wt_env = nullptr;
            size_t _wt_env_len = 0;
            if (_dupenv_s(&_wt_env, &_wt_env_len, "WT_SESSION") == 0 && _wt_env != nullptr) { free(_wt_env); return true; }
#else
            if (std::getenv("WT_SESSION") != nullptr) return true;
#endif
            // 父进程链：pwsh / powershell / WindowsTerminal → UTF-8
            HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if (snap == INVALID_HANDLE_VALUE) return false;
            std::unordered_map<DWORD, std::wstring> procs;
            PROCESSENTRY32 pe;
            pe.dwSize = sizeof(pe);
            if (Process32First(snap, &pe)) {
                do {
                    procs[pe.th32ProcessID] = std::wstring(pe.szExeFile);
                } while (Process32Next(snap, &pe));
            }
            CloseHandle(snap);
            DWORD pid = GetCurrentProcessId();
            for (int depth = 0; depth < 6; depth++) {
                auto it = procs.find(pid);
                if (it == procs.end()) break;
                std::wstring name = it->second;
                std::transform(name.begin(), name.end(), name.begin(),
                               [](wchar_t c) { return (wchar_t)std::towlower(c); });
                if (name.find(L"pwsh") != std::wstring::npos ||
                    name.find(L"powershell") != std::wstring::npos ||
                    name.find(L"windowsterminal") != std::wstring::npos)
                    return true;
                // 找父 pid：需再次遍历
                pid = 0;
                for (auto& [ppid, pn] : procs)
                    if (pn == it->second) { /* skip */ }
                // 重新扫描找父进程
                HANDLE s2 = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
                if (s2 == INVALID_HANDLE_VALUE) break;
                PROCESSENTRY32 pe2;
                pe2.dwSize = sizeof(pe2);
                if (Process32First(s2, &pe2)) {
                    do {
                        if (pe2.th32ProcessID == it->first) { pid = pe2.th32ParentProcessID; break; }
                    } while (Process32Next(s2, &pe2));
                }
                CloseHandle(s2);
                if (pid == 0) break;
            }
            return false;
        }();
        return modern;
    }

    static int console_output_cp() {
        if (out_cp_cache == 0) {
            if (!stdout_is_console()) {
                out_cp_cache = 65001;          // 重定向/管道 → UTF-8
            } else if (is_modern_terminal()) {
                out_cp_cache = 65001;          // Windows Terminal → UTF-8
            } else {
                out_cp_cache = (int)GetConsoleOutputCP();  // 老 cmd 936 → GBK
            }
        }
        return out_cp_cache;
    }
    static int console_input_cp() {
        if (in_cp_cache == 0) {
            if (!stdin_is_console()) {
                in_cp_cache = 65001;
            } else if (is_modern_terminal()) {
                in_cp_cache = 65001;
            } else {
                in_cp_cache = (int)GetConsoleCP();
            }
        }
        return in_cp_cache;
    }
    static int system_ansi_cp() {
        if (ansi_cp_cache == 0) ansi_cp_cache = (int)GetACP();
        return ansi_cp_cache;
    }
    static bool is_console_redirected() { return GetConsoleOutputCP() == 0; }
    static Encoding console_output_encoding() { return from_codepage(console_output_cp()); }
    static Encoding console_input_encoding()  { return from_codepage(console_input_cp()); }
    static Encoding system_ansi_encoding()    { return from_codepage(system_ansi_cp()); }
    static void cache_clear() { out_cp_cache = in_cp_cache = ansi_cp_cache = 0; }
};

int Environment::out_cp_cache = 0;
int Environment::in_cp_cache = 0;
int Environment::ansi_cp_cache = 0;

// ---- 文本编码识别 ----
export class TextDetector {
    static bool is_valid_utf8_seq(const std::string_view s, size_t& i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { i++; return true; }
        int len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC2) ? 2 : 0;
        if (len == 0 || i + len > s.size()) return false;
        if (c >= 0xE0 && c <= 0xEF && (unsigned char)s[i + 1] < 0x80) return false;
        for (int j = 1; j < len; j++)
            if (((unsigned char)s[i + j] & 0xC0) != 0x80) return false;
        uint32_t cp = 0;
        if (len == 2) cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
        else if (len == 3) cp = ((c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) | ((unsigned char)s[i + 2] & 0x3F);
        else cp = ((c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) | (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
        return true;
    }

    static int count_utf8_failures(std::string_view s) {
        int fail = 0;
        for (size_t i = 0; i < s.size();)
            if (!is_valid_utf8_seq(s, i)) { fail++; i++; }
        return fail;
    }

    static int count_gbk_failures(std::string_view s) {
        int fail = 0;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80) { i++; continue; }
            if (c >= 0x81 && c <= 0xFE && i + 1 < s.size()) {
                unsigned char c2 = (unsigned char)s[i + 1];
                if (c2 >= 0x40 && c2 <= 0xFE && c2 != 0x7F) { i += 2; continue; }
            }
            fail++; i++;
        }
        return fail;
    }

    static int count_big5_failures(std::string_view s) {
        int fail = 0;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80) { i++; continue; }
            if (c >= 0x81 && c <= 0xFE && i + 1 < s.size()) {
                unsigned char c2 = (unsigned char)s[i + 1];
                if ((c2 >= 0x40 && c2 <= 0x7E) || (c2 >= 0xA1 && c2 <= 0xFE)) { i += 2; continue; }
            }
            fail++; i++;
        }
        return fail;
    }

public:
    static bool check_bom(std::string_view s, Encoding& out) {
        if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) { out = Encoding::Utf8Bom; return true; }
        if (s.size() >= 4 && (unsigned char)s[0] == 0x00 && (unsigned char)s[1] == 0x00 && (unsigned char)s[2] == 0xFE && (unsigned char)s[3] == 0xFF) { out = Encoding::Utf32Be; return true; }
        if (s.size() >= 4 && (unsigned char)s[0] == 0xFF && (unsigned char)s[1] == 0xFE && (unsigned char)s[2] == 0x00 && (unsigned char)s[3] == 0x00) { out = Encoding::Utf32Le; return true; }
        if (s.size() >= 2 && (unsigned char)s[0] == 0xFE && (unsigned char)s[1] == 0xFF) { out = Encoding::Utf16Be; return true; }
        if (s.size() >= 2 && (unsigned char)s[0] == 0xFF && (unsigned char)s[1] == 0xFE) { out = Encoding::Utf16Le; return true; }
        return false;
    }

    static bool is_valid_utf8(std::string_view s) { return count_utf8_failures(s) == 0; }
    static bool is_valid_gbk(std::string_view s)  { return count_gbk_failures(s) == 0; }

    static bool looks_chinese(std::string_view s) {
        int cjk = 0, total = 0;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80) { i++; total++; continue; }
            size_t start = i;
            if (!is_valid_utf8_seq(s, i)) { i++; continue; }
            total++;
            if (i - start == 3) cjk++;
        }
        return total > 0 && (double)cjk / total > 0.1;
    }

    static Encoding detect(std::string_view bytes) {
        if (bytes.empty()) return Encoding::Utf8;
        Encoding bom;
        if (check_bom(bytes, bom)) return bom;
        // 纯 ASCII → UTF-8
        bool all_ascii = true;
        for (unsigned char c : bytes)
            if (c >= 0x80) { all_ascii = false; break; }
        if (all_ascii) return Encoding::Utf8;
        // UTF-8 严格校验
        if (count_utf8_failures(bytes) == 0) return Encoding::Utf8;
        // CJK 双字节编码试探：选无效率最低者
        int f_gbk = count_gbk_failures(bytes);
        int f_big5 = count_big5_failures(bytes);
        int best = std::min(f_gbk, f_big5);
        if (f_gbk == 0) return Encoding::Gbk;
        if (f_big5 == 0) return Encoding::Big5;
        if (best < (int)bytes.size() / 4) return f_gbk <= f_big5 ? Encoding::Gbk : Encoding::Big5;
        // 回退：系统 ANSI 码页
        return from_codepage(Environment::system_ansi_cp());
    }
};

// ---- 编码转换（严格模式） ----
export class Converter {
    static std::string charset_of(Encoding e) {
        int cp = to_codepage(e);
        if (cp < 0) throw std::runtime_error("encoding::Converter: UTF-16/32 direct conversion not supported, use UTF-8 intermediate");
        return "CP" + std::to_string(cp);
    }

    static std::string fail(const std::string& msg, Encoding e) {
        return "encoding::Converter: " + msg + " (" + std::string(to_string(e)) + ")";
    }

public:
    static std::string to_utf8(std::string_view src, Encoding enc) {
        if (src.empty()) return {};
        if (is_utf8_family(enc)) {
            // 去 BOM（若存在）
            if (enc == Encoding::Utf8Bom && src.size() >= 3 &&
                (unsigned char)src[0] == 0xEF && (unsigned char)src[1] == 0xBB && (unsigned char)src[2] == 0xBF)
                return std::string(src.substr(3));
            return std::string(src);
        }
        if (enc == Encoding::Utf16Le || enc == Encoding::Utf16Be) {
            if (src.size() % 2 != 0) throw std::runtime_error(fail("odd-length UTF-16 input", enc));
            std::u16string u16;
            u16.reserve(src.size() / 2);
            bool le = (enc == Encoding::Utf16Le);
            for (size_t i = 0; i + 1 < src.size(); i += 2) {
                char16_t c = le ? (char16_t)((unsigned char)src[i] | ((unsigned char)src[i + 1] << 8))
                                : (char16_t)(((unsigned char)src[i] << 8) | (unsigned char)src[i + 1]);
                u16.push_back(c);
            }
            try {
                return boost::locale::conv::utf_to_utf<char>(u16.data(), u16.data() + u16.size());
            } catch (const std::exception& e) {
                throw std::runtime_error(fail(std::string("UTF-16→UTF-8: ") + e.what(), enc));
            }
        }
        try {
            return boost::locale::conv::to_utf<char>(std::string(src), charset_of(enc));
        } catch (const std::exception& e) {
            throw std::runtime_error(fail(std::string("conversion: ") + e.what(), enc));
        }
    }

    static std::string from_utf8(std::string_view utf8, Encoding target) {
        if (utf8.empty()) return {};
        if (is_utf8_family(target)) {
            std::string out(utf8);
            if (target == Encoding::Utf8Bom) out.insert(0, "\xEF\xBB\xBF");
            return out;
        }
        if (target == Encoding::Utf16Le || target == Encoding::Utf16Be) {
            std::u16string u16;
            try {
                u16 = boost::locale::conv::utf_to_utf<char16_t>(utf8.data(), utf8.data() + utf8.size());
            } catch (const std::exception& e) {
                throw std::runtime_error(fail(std::string("UTF-8→UTF-16: ") + e.what(), target));
            }
            std::string out;
            out.reserve(u16.size() * 2);
            bool le = (target == Encoding::Utf16Le);
            for (char16_t c : u16) {
                out.push_back((char)(le ? (c & 0xFF) : (c >> 8)));
                out.push_back((char)(le ? (c >> 8) : (c & 0xFF)));
            }
            return out;
        }
        try {
            return boost::locale::conv::from_utf<char>(std::string(utf8), charset_of(target));
        } catch (const std::exception& e) {
            throw std::runtime_error(fail(std::string("conversion: ") + e.what(), target));
        }
    }

    static std::string convert(std::string_view src, Encoding from, Encoding to) {
        if (from == to) return std::string(src);
        return from_utf8(to_utf8(src, from), to);
    }
};

// ---- 友好门面 ----
export class Codec {
public:
    static std::string to_console(const std::string& utf8) {
        auto enc = Environment::console_output_encoding();
        if (is_utf8_family(enc)) return utf8;  // fast path
        return Converter::from_utf8(utf8, enc);
    }

    static std::string from_console(const std::string& s) {
        auto enc = Environment::console_input_encoding();
        if (is_utf8_family(enc)) return s;  // fast path
        return Converter::to_utf8(s, enc);
    }

    static std::string read_file_auto(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("encoding::Codec: cannot read " + path);
        std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        Encoding enc = TextDetector::detect(bytes);
        return Converter::to_utf8(bytes, enc);
    }

    static void write_file_auto(const std::string& path, const std::string& utf8,
                                Encoding target = Encoding::Utf8, bool bom = false) {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("encoding::Codec: cannot write " + path);
        std::string out = Converter::from_utf8(utf8, target);
        if (bom) {
            if (target == Encoding::Utf8) f.write("\xEF\xBB\xBF", 3);
            else if (target == Encoding::Utf16Le) f.write("\xFF\xFE", 2);
            else if (target == Encoding::Utf16Be) f.write("\xFE\xFF", 2);
        }
        f.write(out.data(), (std::streamsize)out.size());
    }

    static std::string to_utf8(std::string_view src) {
        return Converter::to_utf8(src, TextDetector::detect(src));
    }

    static std::string from_utf8(std::string_view utf8) {
        return Converter::from_utf8(utf8, from_codepage(Environment::system_ansi_cp()));
    }

    static void print_utf8(const std::string& utf8) {
        std::print("{}", to_console(utf8));
    }
};

}  // namespace voc_enc
