module;
#include <windows.h>
export module cli;
import std;

namespace fs = std::filesystem;

export struct CliArgs {
    std::string models;
    std::string work;
    std::string out_wav;
    int         steps  = 32;
    float       cfg    = 4.0f;
    std::string method = "apg";
    std::string enc    = "vae_encoder.pt";
    std::string text_file;
};

export std::string exe_dir() {
    char buf[MAX_PATH];
    DWORD len = GetModuleFileNameA(NULL, buf, MAX_PATH);
    if (len == 0 || len == MAX_PATH) throw std::runtime_error("GetModuleFileNameA failed");
    return std::string(buf, len).substr(0, std::string(buf, len).find_last_of("\\/"));
}

export std::string resolve_dir(const std::string& d) {
    std::error_code ec;
    auto ad = fs::absolute(d, ec);
    if (!ec && fs::exists(ad)) return ad.string();
    auto base = fs::path(exe_dir()).parent_path();
    for (int i = 0; i < 5; i++) {
        auto alt = fs::absolute(base / d, ec);
        if (!ec && fs::exists(alt)) return alt.string();
        base = base.parent_path();
    }
    return ad.string();
}

export std::string find_text_file(const std::string& cwd_text) {
    if (!cwd_text.empty()) return cwd_text;
    auto root = fs::path(exe_dir()).parent_path();
    for (auto c : {root.parent_path().parent_path() / "input" / "input.txt",
                   root.parent_path() / "input" / "input.txt",
                   root / "input" / "input.txt",
                   fs::path("input/input.txt"), fs::path("input/out.txt")})
        if (fs::exists(c)) return c.string();
    return "";
}

export std::string make_out_path(const std::string& text_file, const std::string& voice_name) {
    return (fs::path(exe_dir()).parent_path() / "output_audio" /
            (fs::path(text_file).stem().string() + "_" + voice_name + ".wav")).string();
}

export std::string resolve_out_wav(const std::string& out_wav, const std::string& text_file, const std::string& voice_name) {
    if (out_wav.empty()) return make_out_path(text_file, voice_name);
    if (!fs::path(out_wav).is_absolute() &&
        fs::exists((fs::path(exe_dir()).parent_path() / out_wav).parent_path()))
        return (fs::path(exe_dir()).parent_path() / out_wav).string();
    return out_wav;
}

export CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    a.models = resolve_dir((argc > 1) ? argv[1] : "exported_models/longcat_3.5b");
    a.work   = resolve_dir((argc > 2) ? argv[2] : "");
    if (argc > 3) a.out_wav = argv[3];
    if (argc > 4) a.steps   = std::atoi(argv[4]);
    if (argc > 5) a.cfg     = static_cast<float>(std::atof(argv[5]));
    if (argc > 6) a.method  = argv[6];
    if (argc > 7) a.enc     = argv[7];
    if (argc > 8) a.text_file = argv[8];
    return a;
}
