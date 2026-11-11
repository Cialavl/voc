module;
#include <torch/torch.h>
#include <torch/script.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cpu.h>
#include <sentencepiece_processor.h>
#include <cstdlib>
#include <windows.h>

// torch_engine.cppm — TorchScript/AOT 模型加载与 ODE 推理（模块包装）
// torch / sentencepiece 非模块化，只能在全局模块片段 include，不能 import。
// 外部通过 `import torch_engine;` 调用 synthesize()，无需再 include 任何 torch/sentencepiece 头。

export module torch_engine;

import std.compat;
import cli;
import encoding;
import text_utils;
import audio_io;

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

constexpr double kFrameSec = 2048.0 / 24000.0;
constexpr int    kSR      = 24000;
constexpr int64_t kLDim   = 64;

// fs::path::string() 返回 ANSI/GBK；显示统一用 UTF-8
static std::string u8path(const fs::path& p) {
    auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() / 1000.0;
}

// 读环境变量：std::getenv 在 /sdl 下会升级为 C4996 错误（未定义 _CRT_SECURE_NO_WARNINGS 的配置），
// 统一走 MSVC 推荐的 _dupenv_s。返回 nullopt 表示变量不存在，空串表示存在但为空。
static std::optional<std::string> env_var(const char* k) {
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, k) != 0 || buf == nullptr) return std::nullopt;
    std::string v(buf);
    std::free(buf);
    return v;
}

// 线程数：VOC_THREADS 覆盖（调参用）。实测 SMT 全开 + 反自旋最优（7.04s/步 vs 8线程 7.52s/步）
static int tuned_thread_count() {
    if (auto s = env_var("VOC_THREADS"); s && !s->empty()) {
        int v = std::atoi(s->c_str());
        if (v > 0 && v <= 64) return v;
    }
    return static_cast<int>(std::thread::hardware_concurrency());
}

// OpenMP 反自旋：必须在 libiomp 初始化（首个并行区）前设置；set_env_default 允许外部环境变量覆盖
static void set_env_default(const char* k, const char* v) {
    if (!env_var(k)) _putenv_s(k, v);
}

static void tune_openmp() {
    set_env_default("OMP_WAIT_POLICY", "passive");
    set_env_default("KMP_BLOCKTIME", "0");
    if (HMODULE h = GetModuleHandleW(L"libiomp5md.dll"))
        if (auto set_blocktime = reinterpret_cast<void (*)(int)>(GetProcAddress(h, "kmp_set_blocktime"))) {
            auto bt = env_var("KMP_BLOCKTIME");
            set_blocktime(bt && !bt->empty() ? std::atoi(bt->c_str()) : 0);
        }
}

struct PkgInfo {
    std::string dir;
    int64_t LT = 128, TL = 128;
};

struct DitRunner {
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> pkg;
    std::unique_ptr<torch::inductor::AOTIModelContainerRunnerCpu> cpu;
    bool use_8_args = false;
    std::vector<at::Tensor> run(const std::vector<at::Tensor>& a) {
        return pkg ? pkg->run(a) : cpu->run(a);
    }
};

static PkgInfo find_pkg(const std::string& models) {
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

// 定位 pkg 内的 .pyd 与 weights blob（AOTI 包内文件名是哈希，须搜索）
static void find_pyd_and_blob(const std::string& pkgdir, std::string& pyd, std::string& blob) {
    for (auto& d : fs::recursive_directory_iterator(pkgdir)) {
        if (d.path().extension() == ".pyd") pyd = d.path().string();
        else if (d.path().extension() == ".blob" || d.path().filename().string().find("weights") != std::string::npos)
            if (fs::file_size(d.path()) > 100 * 1024 * 1024) blob = d.path().string();
    }
}

// 并行预读：把 blob 拉进 OS 缓存（NVMe 多线程顺序读 ~3GB/s，预热后模型内部 mmap 缺页走内存）
// 每线程独立句柄：同步句柄被多线程并发 ReadFile 属未定义行为
static void prefetch_file(const std::string& path, int nthreads = 8) {
    constexpr size_t kWin = 64ull * 1024 * 1024; // 64MB 窗口
    auto wpath = fs::path(path).wstring();
    LARGE_INTEGER sz{};
    {
        HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return;
        GetFileSizeEx(hf, &sz);
        CloseHandle(hf);
    }
    const int64_t total = sz.QuadPart;
    const int64_t nwins = (total + static_cast<int64_t>(kWin) - 1) / static_cast<int64_t>(kWin);
    std::atomic<int64_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t)
        pool.emplace_back([&, t] {
            std::vector<char> sink(kWin); // 读即缓存，数据用后即弃
            HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (hf == INVALID_HANDLE_VALUE) return;
            int64_t i;
            while ((i = next.fetch_add(1)) < nwins) {
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>((i * static_cast<int64_t>(kWin)) & 0xFFFFFFFF);
                ov.OffsetHigh = static_cast<DWORD>((i * static_cast<int64_t>(kWin)) >> 32);
                DWORD got = 0;
                ReadFile(hf, sink.data(), kWin, &got, &ov);
            }
            CloseHandle(hf);
        });
    for (auto& th : pool) th.join();
}

static std::unique_ptr<DitRunner> load_dit(const std::string& pkgdir,
                                           torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t) {
    auto r = std::make_unique<DitRunner>();
    std::string pyd, blob;
    find_pyd_and_blob(pkgdir, pyd, blob);
    auto t_all = Clock::now();
    try {
        if (pyd.empty()) throw std::runtime_error("no .pyd under " + pkgdir);
        // 预读与 runner 构造（加载 .pyd/解析符号）并行，互不依赖
        auto pre = std::thread([&] { if (!blob.empty()) prefetch_file(blob); });
        auto t0 = Clock::now();
        r->cpu = std::make_unique<torch::inductor::AOTIModelContainerRunnerCpu>(pyd, 1, false);
        std::print(" [pyd {}ms]", ms_since(t0));
        if (!blob.empty()) {
            pre.join();
            t0 = Clock::now();
            r->cpu->update_constant_buffer_from_blob(blob);
            std::print(" [weights {}ms]", ms_since(t0));
        } else {
            pre.join();
        }
        std::print(" (direct mode, total {:.1f}s)", ms_since(t_all) / 1000.0);
    } catch (const std::exception& e) {
        std::println("\n   direct mode failed: {}; fallback package-dir mode ...", e.what());
        auto t0 = Clock::now();
        r->pkg = std::make_unique<torch::inductor::AOTIModelPackageLoader>(pkgdir);
        std::print(" (package-dir mode, {:.1f}s)", ms_since(t0) / 1000.0);
    }
    try {
        r->run({torch::randn({1, 1, 64}), torch::randn({1, 1, 768}), tl_t, torch::full({1}, 0.0f), mask_t, cm_t,
                torch::empty({0}), torch::zeros({1, 1, 64})});
        r->use_8_args = true;
    } catch (const std::exception&) { r->use_8_args = false; }
    return r;
}

static std::vector<std::string> split_text_chunks(sentencepiece::SentencePieceProcessor& sp,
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

static torch::Tensor process_chunk(sentencepiece::SentencePieceProcessor& sp,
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

// 高层入口：加载模型 → 推理 → 写 wav。返回 0 成功 / 1 失败。
export int synthesize(const CliArgs& args) {
    std::println("=== LongCat Voice Clone (C++ / LibTorch {}) ===", TORCH_VERSION);

    try {
        tune_openmp();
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
        at::set_num_threads(tuned_thread_count());
        at::set_num_interop_threads(2);
        torch::NoGradGuard nograd;

        // [3] DiT 加载（预读 + 常量拷贝 ~15s）与 [1][2]（~2s）并行：互不依赖的加载路径
        torch::Tensor tl_t, mask_t, cm_t;
        std::unique_ptr<DitRunner> dit;
        std::exception_ptr dit_err;
        auto t_dit = Clock::now();
        std::thread dit_loader([&] {
            try { dit = load_dit(PKGI.dir, tl_t, mask_t, cm_t); }
            catch (...) { dit_err = std::current_exception(); }
        });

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

        std::print("[3] AOT DiT: {} ...", u8path(fs::path(PKGI.dir)));
        dit_loader.join();
        if (dit_err) std::rethrow_exception(dit_err);
        std::println(" OK ({:.1f}s)", ms_since(t_dit) / 1000.0);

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
