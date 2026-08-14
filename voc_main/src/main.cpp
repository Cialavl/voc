// main.cpp — LongCat-AudioDiT-3.5B voice cloning 入口
// C++23 模块化 | LibTorch | AVX512 CPU inference
// torch/sentencepiece 已封装进 torch_engine 模块，此处只做 CLI 编排。

#include <cstdio>   // stderr 是宏，模块不传播宏，需单独 include

import std.compat;
import cli;
import torch_engine;

namespace fs = std::filesystem;

// fs::path::string() 返回 ANSI/GBK；显示统一用 UTF-8
static std::string u8path(const fs::path& p) {
    auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

int main(int argc, char** argv) {
    auto args = parse_args(argc, argv);
    if (args.work.empty()) {
        std::println(stderr, "usage: voc_main.exe [models] <work> [out.wav] [steps] [cfg] [apg|cfg] [enc.pt] [text.txt]");
        return 1;
    }

    auto voice_name = fs::path(args.work).filename().string();
    if (voice_name.empty() || voice_name == ".") voice_name = "unknown";

    args.text_file = find_text_file(args.text_file);
    if (args.text_file.empty()) { std::println(stderr, "ERROR: no text file found"); return 1; }

    args.out_wav = resolve_out_wav(args.out_wav, args.text_file, voice_name);

    std::println("\n[0] === INPUTS ===");
    std::println("  models     = {}", u8path(fs::weakly_canonical(args.models)));
    std::println("  work       = {}", u8path(fs::weakly_canonical(args.work)));
    std::println("  text_file  = {}", u8path(fs::weakly_canonical(args.text_file)));
    std::println("  output     = {}", u8path(fs::weakly_canonical(args.out_wav)));
    std::println("  steps={}  cfg={}  method={}", args.steps, args.cfg, args.method);

    return synthesize(args);
}
