#pragma once
// tvlib 常驻引擎：自己掌控模型生命周期，加载一次、多次生成。
//
//   Engine engine;
//   if (!engine.load(models_dir, voice_dir, events).ok) { ... }   // 几十秒，只做一次
//   engine.generate(text, out_wav, events);                      // 每次几秒
//   engine.generate(...);                                        // 复用，不再加载
//
// 与一次性 synthesize() 的分工：
//   * synthesize()：无脑调用，内部有进程级缓存，适合绝大多数场景；
//   * Engine      ：想显式控制「什么时候加载 / 什么时候释放 / 换模型换音色」时用。
//
// 线程模型：Engine 不是线程安全的，同一时刻只能有一个线程调用；
// 需要在后台跑请用 tvlib/runner.h 的 Runner（它内部持有一个 Engine）。
#include "tvlib/tts.h"

#include <memory>
#include <stop_token>
#include <string>

namespace tvlib {

class Engine {
public:
    Engine();
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // 预加载模型 + 音色包（几十秒）。
    //   models_dir / encoder 变化 → 重新加载全部模型
    //   voice_dir 变化            → 只重新编码参考音（毫秒级）
    //   都没变                    → 直接返回 ok，不重复加载
    Status load(const std::string& models_dir, const std::string& voice_dir,
                const Events& events = {}, std::stop_token stop = {},
                const std::string& encoder = "vae_encoder.pt");

    // 用已加载的模型生成一段台词。
    // 要求 models_dir / voice_dir 与已加载的一致；不一致返回错误（不会偷偷重载），
    // 请先调 load()。想「不一致就自动加载」用 synthesize()。
    Result generate(const Request& req, const Events& events = {}, std::stop_token stop = {});

    // load() + generate() 的便捷组合：参数不一致时先按需加载。
    Result synthesize(const Request& req, const Events& events = {}, std::stop_token stop = {});

    // 卸载模型，把内存/显存还给系统；下次调用会重新加载。
    void unload();

    bool loaded() const;                    // 模型已加载
    bool has_voice() const;                 // 音色包已编码
    bool matches(const Request& req) const; // 这个 Request 能否直接复用当前状态

    std::string models_dir() const;
    std::string voice_dir() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tvlib
