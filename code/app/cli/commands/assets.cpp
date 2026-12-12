module;
#include <cstdio>

module voc.cli;
import std;
import voc.workflows.assets.models;
import voc.foundation.paths;
import voc.foundation.text;
import voc.workflows.settings.config;

int gsv_models_command(const std::vector<std::string>& args) {
    std::string group="all", root=voc::find_workspace_root(), hub;
    try {
        for (std::size_t i=1;i<args.size();++i) {
            if (args[i]=="--help") { print_usage(); return 0; }
            if (args[i]=="--root" && next_value(args,i,root)) continue;
            if (args[i]=="--group" && next_value(args,i,group)) continue;
            if (args[i]=="--hub" && next_value(args,i,hub)) continue;
            throw std::invalid_argument("无效的模型安装参数："+args[i]);
        }
        voc::vocsp::install_gsv_models(voc::to_path(root),group,hub);
        return 0;
    } catch (const std::exception& e) {
        std::println(stderr,"{}",e.what());
        return 1;
    }
}

int models_command(const std::vector<std::string>&) {
    const voc::AppConfig cfg = voc::AppConfig::load();
    const voc::AppConfig auto_cfg = voc::AppConfig::defaults();
    const std::string program_root = voc::AppConfig::program_models_root();
    std::println("程序目录：{}", voc::exe_directory());
    std::println("默认模型根：{}", program_root.empty() ? "（未找到 models）" : program_root);
    std::println("工作区根：{}", voc::find_workspace_root());
    const auto check_dir = [](const char* label, const std::string& path, const std::string& auto_path) {
        const bool ok = voc::is_directory(path);
        std::println("[{}] {:<14} {}  （{}）", ok ? "OK" : "MISS", label, path,
                     path == auto_path ? "自动" : "手动");
    };
    const auto check_file = [](const char* label, const std::string& path, const std::string& auto_path) {
        const bool ok = !path.empty() && voc::path_exists(path);
        std::println("[{}] {:<14} {}  （{}）", ok ? "OK" : "MISS", label,
                     path.empty() ? "（未设置）" : path,
                     path == auto_path ? "自动" : "手动");
    };
    std::println("—— 龙猫 ——");
    check_dir("longcat", cfg.models_dir, auto_cfg.models_dir);
    check_file("text_encoder", voc::path_join(cfg.models_dir, "text_encoder.pt"),
               voc::path_join(auto_cfg.models_dir, "text_encoder.pt"));
    check_file("vae_encoder", voc::path_join(cfg.models_dir, "vae_encoder.pt"),
               voc::path_join(auto_cfg.models_dir, "vae_encoder.pt"));
    std::println("—— GSV ——");
    check_dir("gsv_models", cfg.gsv_models, auto_cfg.gsv_models);
    check_dir("frontend", cfg.gsv_frontend, auto_cfg.gsv_frontend);
    check_dir("uvr", cfg.gsv_uvr, auto_cfg.gsv_uvr);
    check_dir("training_base", cfg.gsv_training_base, auto_cfg.gsv_training_base);
    {
        const std::string graphs = voc::AppConfig::auto_gsv_train_graphs();
        check_dir("train_graphs", graphs, graphs);
    }
    std::println("—— RVC ——");
    check_dir("rvc_root", cfg.rvc_root, auto_cfg.rvc_root);
    check_file("rvc_model", cfg.rvc_model, auto_cfg.rvc_model);
    check_file("rvc_index", cfg.rvc_index, auto_cfg.rvc_index);
    std::println("—— ASR（共享）——");
    check_file("whisper", cfg.whisper_model, auto_cfg.whisper_model);
    check_file("vad", cfg.vad_model, auto_cfg.vad_model);
    check_file("ctc", cfg.ctc_model, auto_cfg.ctc_model);
    check_file("ctc_vocab", cfg.ctc_vocab, auto_cfg.ctc_vocab);
    std::println("—— 数据 ——");
    check_dir("voices", cfg.voices_dir, auto_cfg.voices_dir);
    check_dir("input", cfg.raw_dir, auto_cfg.raw_dir);
    check_dir("output", cfg.output_dir, auto_cfg.output_dir);
    check_dir("rvc_train", cfg.rvc_train_output, auto_cfg.rvc_train_output);
    return 0;
}
