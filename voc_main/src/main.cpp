// main.cpp — LongCat-AudioDiT-3.5B voice cloning 入口
// C++23 模块化 | LibTorch | AVX512 CPU inference

#include "torch_engine.h"
#include <chrono>
#include <filesystem>
#include <print>
#include <ranges>
#include <string>
#include <thread>
#include <vector>

import cli;
import encoding;
import text_utils;
import audio_io;

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

constexpr double kFrameSec = 2048.0 / 24000.0;
constexpr int    kSR       = 24000;
constexpr int64_t kLDim    = 64;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() / 1000.0;
}

// fs::path::string() 返回 ANSI/GBK；显示统一用 UTF-8
static std::string u8path(const fs::path& p) {
    auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

int main(int argc, char** argv) {
    std::println("=== LongCat Voice Clone (C++ / LibTorch {}) ===", TORCH_VERSION);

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

    try {
        TORCH_CHECK(fs::exists(fs::path(args.work) / "profile.pt"), "profile.pt not found in {}", voc_enc::Codec::to_console(args.work));
        TORCH_CHECK(fs::exists(fs::path(args.work) / "source.txt"), "source.txt not found in {}", voc_enc::Codec::to_console(args.work));

        auto pack = torch::jit::load((fs::path(args.work) / "profile.pt").string());
        auto pwav = pack.attr("prompt_wav").toTensor();
        int64_t Tp = pack.attr("prompt_dur").toTensor().item<int64_t>();
        auto prompt_text = read_text_file((fs::path(args.work) / "source.txt").string());
        auto gen_text = normalize_text(strip(read_text_file(args.text_file)));

        std::println("  prompt_text = \"{}\"", voc_enc::Codec::to_console(prompt_text));
        std::println("  gen_text    = \"{}\"", voc_enc::Codec::to_console(gen_text));
        std::println("  prompt_dur  = {} frames ({:.1f}s)", Tp, Tp * kFrameSec);

        sentencepiece::SentencePieceProcessor sp;
        TORCH_CHECK(sp.Load((fs::path(args.models) / "umt5_spiece.model").string()).ok(), "failed to load spiece model");

        auto PKGI = find_pkg(args.models);
        int64_t LT = PKGI.LT, TL = PKGI.TL;
        std::println("  compiled: LT={} TL={}", LT, TL);

        int64_t max_chars = (int64_t)((double)(LT - Tp) * kFrameSec / kZhRate);
        auto chunks = split_text_chunks(sp, prompt_text, gen_text, TL, max_chars);
        if (chunks.size() > 1)
            std::println("  [info] text split into {} chunks (max {} chars/chunk)", chunks.size(), max_chars);

        torch::manual_seed(1024);
        at::set_num_threads(std::thread::hardware_concurrency());
        at::set_num_interop_threads(2);
        torch::NoGradGuard nograd;

        auto t0 = Clock::now();
        std::print("[1] loading models ...");
        auto te_mod = torch::jit::load((fs::path(args.models) / "text_encoder.pt").string()); te_mod.eval();
        auto ve_mod = torch::jit::load((fs::path(args.models) / args.enc).string()); ve_mod.eval();
        auto vd_mod = torch::jit::load((fs::path(args.models) / "vae_decoder.pt").string()); vd_mod.eval();
        std::println(" ({:.0f}ms)", ms_since(t0));

        t0 = Clock::now();
        std::print("[2] vae encode prompt ...");
        auto lat = ve_mod.forward({pwav}).toTensor().slice(2, 0, -3);
        TORCH_CHECK(lat.size(2) == Tp, "prompt frames mismatch");
        auto prompt_lat = lat.permute({0, 2, 1}).contiguous();
        std::println(" latent{} ({:.0f}ms)", lat.sizes(), ms_since(t0));

        t0 = Clock::now();
        std::print("[3] AOT DiT: {} ...", u8path(fs::path(PKGI.dir)));
        torch::Tensor tl_t, mask_t, cm_t;
        auto dit = load_dit(PKGI.dir, tl_t, mask_t, cm_t);
        std::println(" OK ({:.1f}s)", ms_since(t0) / 1000.0);

        double prompt_time = Tp * kFrameSec;
        auto y0 = torch::randn({1, LT, kLDim});
        auto prompt_noise = y0.slice(1, 0, Tp).clone();
        std::vector<torch::Tensor> wav_segments;
        for (auto&& [ci_v, chunk] : std::views::enumerate(chunks)) {
            if (chunks.size() > 1) std::println("\n--- chunk {}/{} ---", ci_v + 1, chunks.size());
            auto seg = process_chunk(sp, chunk, prompt_text, prompt_lat, Tp, prompt_time, LT, TL, kLDim,
                                     prompt_noise, te_mod, vd_mod, *dit, tl_t, mask_t, cm_t,
                                     args.steps, args.cfg, args.method);
            if (seg.defined()) wav_segments.push_back(seg);
        }
        if (wav_segments.empty()) { std::println(stderr, "ERROR: all chunks trimmed to zero"); return 1; }
        auto w = (wav_segments.size() == 1) ? wav_segments[0] : torch::cat(wav_segments).contiguous();
        fs::create_directories(fs::path(args.out_wav).parent_path());
        write_wav(args.out_wav, w.data_ptr<float>(), w.numel(), kSR);
        std::println("[7] saved: {} ({:.1f}s)", u8path(fs::path(args.out_wav)), (double)w.numel() / kSR);
    } catch (const std::exception& e) {
        std::println(stderr, "\nERROR: {}", e.what());
        return 1;
    }
    std::println("\nDone!");
    return 0;
}
