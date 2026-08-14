// torch_engine.cpp — TorchScript/AOT 模型加载与 ODE 推理
// 传统翻译单元：torch/sentencepiece 非模块化，必须 include

#include "torch_engine.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <print>
#include <string>
#include <vector>

import text_utils;
import audio_io;

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

constexpr double kFrameSec = 2048.0 / 24000.0;

// fs::path::string() 返回 ANSI/GBK；显示统一用 UTF-8
static std::string u8path(const fs::path& p) {
    auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() / 1000.0;
}

PkgInfo find_pkg(const std::string& models) {
    PkgInfo best;
    int count = 0;
    for (auto& e : fs::directory_iterator(models)) {
        if (!e.is_directory()) continue;
        auto name = e.path().filename().string();
        if (name.rfind("dit_lt", 0) != 0 || name.find("_pkg") == std::string::npos) continue;
        if (name.find("cuda") != std::string::npos) continue;
        count++;
        if (fs::exists(e.path() / "shape.txt")) {
            std::ifstream f(e.path() / "shape.txt");
            int64_t lt = 128, tl = 128;
            if (f >> lt >> tl && best.dir.empty()) {
                best.dir = e.path().string(); best.LT = lt; best.TL = tl;
            }
        }
        if (best.dir.empty()) best.dir = e.path().string();
    }
    if (count > 1) std::println(stderr, "  [warn] {} packages found; using {}", count, u8path(fs::path(best.dir)));
    if (!best.dir.empty()) return best;
    throw std::runtime_error("no dit_lt*_pkg under " + models);
}

std::unique_ptr<DitRunner> load_dit(const std::string& pkgdir,
                                    torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t) {
    auto r = std::make_unique<DitRunner>();
    try {
        r->pkg = std::make_unique<torch::inductor::AOTIModelPackageLoader>(pkgdir);
        std::print(" (package-dir mode)");
    } catch (const std::exception& e) {
        std::println("\n   package-dir mode failed: {}", e.what());
        std::print("   trying direct .pyd + weights.blob ...");
        std::string pyd, blob;
        for (auto& d : fs::recursive_directory_iterator(pkgdir)) {
            if (d.path().extension() == ".pyd") pyd = d.path().string();
            else if (d.path().extension() == ".blob" || d.path().filename().string().find("weights") != std::string::npos)
                if (fs::file_size(d.path()) > 100 * 1024 * 1024) blob = d.path().string();
        }
        if (pyd.empty()) throw std::runtime_error("no .pyd under " + pkgdir);
        std::println("\n   pyd:  {}", u8path(fs::path(pyd)));
        r->cpu = std::make_unique<torch::inductor::AOTIModelContainerRunnerCpu>(pyd, 0, false);
        if (!blob.empty()) { r->cpu->update_constant_buffer_from_blob(blob); r->cpu->swap_constant_buffer(); }
    }
    try {
        r->run({torch::randn({1, 1, 64}), torch::randn({1, 1, 768}), tl_t, torch::full({1}, 0.0f), mask_t, cm_t,
                torch::empty({0}), torch::zeros({1, 1, 64})});
        r->use_8_args = true;
    } catch (const std::exception&) { r->use_8_args = false; }
    return r;
}

std::vector<std::string> split_text_chunks(sentencepiece::SentencePieceProcessor& sp,
                                           const std::string& prompt_text, const std::string& gen_text,
                                           int64_t TL, int64_t max_chars) {
    auto full_ids = sp.EncodeAsIds(prompt_text + " " + gen_text);
    if ((int64_t)full_ids.size() + 1 <= TL && (max_chars == 0 || count_utf8_chars(gen_text) <= max_chars))
        return {gen_text};
    auto prompt_ids = sp.EncodeAsIds(prompt_text + " ");
    int64_t prompt_size = (int64_t)prompt_ids.size();
    std::vector<std::string> sentences;
    std::string cur;
    for (size_t i = 0; i < gen_text.size();) {
        size_t start = i;
        uint32_t cp = next_cp(gen_text, i);
        cur.append(gen_text, start, i - start);
        bool delim = (cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F || cp == 0xFF1B ||
                      cp == '~' || cp == '.' || cp == '!' || cp == '?');
        if (delim) { sentences.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) sentences.push_back(cur);
    std::vector<std::string> chunks;
    std::string chunk;
    int64_t c_tok = 0, c_chr = 0;
    for (auto& s : sentences) {
        auto s_ids = sp.EncodeAsIds(s);
        int64_t st = (int64_t)s_ids.size(), sc = count_utf8_chars(s);
        if ((prompt_size + c_tok + st + 1 <= TL) && (max_chars == 0 || c_chr + sc <= max_chars)) {
            chunk += s; c_tok += st; c_chr += sc;
        } else {
            if (!chunk.empty()) { chunks.push_back(chunk); chunk.clear(); c_tok = 0; c_chr = 0; }
            if (prompt_size + st + 1 <= TL) { chunk = s; c_tok = st; c_chr = sc; }
            else {
                std::println(stderr, "  [warn] sentence too long ({} tokens) for TL={}, will be truncated", st, TL);
                chunk = s; c_tok = st; c_chr = sc;
            }
        }
    }
    if (!chunk.empty()) chunks.push_back(chunk);
    return chunks;
}

torch::Tensor process_chunk(sentencepiece::SentencePieceProcessor& sp,
                            const std::string& chunk, const std::string& prompt_text,
                            const torch::Tensor& prompt_lat, int64_t Tp, double prompt_time,
                            int64_t LT, int64_t TL, int64_t LDIM,
                            const torch::Tensor& prompt_noise,
                            torch::jit::Module& te_mod, torch::jit::Module& vd_mod,
                            DitRunner& dit, torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t,
                            int steps, float cfg, const std::string& method) {
    auto t0 = Clock::now();
    std::string txt = prompt_text + " " + chunk;
    auto v = sp.EncodeAsIds(txt);
    v.push_back(1);
    int64_t TLEN = std::min<int64_t>((int64_t)v.size(), TL);
    auto ids = torch::zeros({1, TL}, torch::kLong);
    auto amask = torch::zeros({1, TL}, torch::kBool);
    auto idp = ids.data_ptr<int64_t>();
    auto mp = amask.data_ptr<bool>();
    for (int64_t i = 0; i < TLEN; i++) { idp[i] = v[i]; mp[i] = true; }
    tl_t = torch::tensor({TLEN}, torch::kLong);

    double max_gen = (double)(LT - Tp) * kFrameSec;
    double dur = approx_dur(chunk, max_gen);
    double apd = approx_dur(prompt_text, max_gen);
    double ratio = std::min(1.5, std::max(1.0, prompt_time / apd));
    dur = std::min(dur * ratio, max_gen);
    int64_t GEN = std::max<int64_t>(1, (int64_t)(dur / kFrameSec));
    std::println("  tokenize: TLEN={} GEN={} ({:.0f}ms)", TLEN, GEN, ms_since(t0));

    t0 = Clock::now();
    auto emb = te_mod.forward({ids, amask}).toTensor().contiguous();
    auto embz = torch::zeros_like(emb);
    std::println("  text enc ({:.0f}ms)", ms_since(t0));

    auto lc = torch::zeros({1, LT, LDIM});
    lc.slice(1, 0, Tp).copy_(prompt_lat);
    auto lc0 = torch::zeros_like(lc);
    mask_t = torch::zeros({1, LT}, torch::kBool);
    mask_t.slice(1, 0, Tp + GEN).fill_(true);
    cm_t = amask;

    std::println("  ODE {} steps ...", steps - 1);
    auto y0 = torch::randn({1, LT, LDIM});
    auto x = y0.clone();
    torch::Tensor runavg;
    float dt = 1.0f / (steps - 1);
    for (int i = 0; i < steps - 1; i++) {
        t0 = Clock::now();
        float tv = (float)i / (steps - 1);
        auto tt = torch::full({1}, tv);
        x.slice(1, 0, Tp).copy_(prompt_noise * (1.0f - tv) + lc.slice(1, 0, Tp) * tv);
        std::vector<at::Tensor> ca = {x, emb, tl_t, tt, mask_t, cm_t, lc};
        std::vector<at::Tensor> na = {x, embz, tl_t, tt, mask_t, cm_t, lc0};
        if (dit.use_8_args) {
            ca.insert(ca.begin() + 6, torch::empty({0}));
            na.insert(na.begin() + 6, torch::empty({0}));
        }
        auto pred = dit.run(ca)[0];
        x.slice(1, 0, Tp).zero_();
        auto nullp = dit.run(na)[0];
        torch::Tensor vv;
        if (method == "apg") {
            auto xs = x.slice(1, Tp, Tp + GEN);
            auto ps = xs + (1.0f - tv) * pred.slice(1, Tp, Tp + GEN);
            auto ns = xs + (1.0f - tv) * nullp.slice(1, Tp, Tp + GEN);
            auto diff = ps - ns;
            if (!runavg.defined()) runavg = torch::zeros_like(diff);
            runavg = diff + (-0.3f) * runavg;
            diff = runavg;
            auto v0 = diff.to(torch::kDouble);
            auto v1 = ps.to(torch::kDouble);
            auto nrm = v1.pow(2).sum({1, 2}, true).sqrt();
            v1 = v1 / torch::clamp_min(nrm, 1e-12);
            auto par = (v0 * v1).sum({1, 2}, true) * v1;
            auto orth = v0 - par;
            auto upd = (orth + 0.5 * par).to(torch::kFloat);
            auto guided = ps + cfg * upd;
            auto out = (guided - xs) / (1.0f - tv);
            vv = torch::zeros({1, LT, LDIM});
            vv.slice(1, Tp, Tp + GEN).copy_(out);
        } else {
            vv = pred + (pred - nullp) * cfg;
        }
        x = x + vv * dt;
        if ((i + 1) % 10 == 0 || i == steps - 2)
            std::println("   step {}/{} ({:.4f}s)", i + 1, steps - 1, ms_since(t0) / 1000.0);
    }
    t0 = Clock::now();
    auto genlat = x.slice(1, Tp, Tp + GEN).permute({0, 2, 1}).contiguous();
    auto wav = vd_mod.forward({genlat}).toTensor();
    auto w1 = wav[0][0].contiguous();
    int64_t cn = trim_tail(w1.data_ptr<float>(), w1.numel(), 24000);
    std::println("  vae dec wav{} trimmed={:.2f}s ({:.0f}ms)", wav.sizes(),
                 (double)(w1.numel() - cn) / 24000, ms_since(t0));
    return cn > 0 ? w1.slice(0, 0, cn).contiguous() : torch::Tensor{};
}
