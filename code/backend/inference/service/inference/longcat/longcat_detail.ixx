export module voc.inference.longcat.detail;
import std;
import voc.inference.longcat;

// 服务核心与模型适配器之间的内部契约：只使用项目自有类型。
// 真实适配器 import tvlib.runtime；测试可用 fake 实现同一接口，不链接模型库。

export namespace voc::inference::longcat::detail {

using UpdateSink = std::function<void(const Update&)>;

class Backend {
public:
    virtual ~Backend() = default;

    // 同步执行加载（运行在会话工作线程）：返回结果；进度经 sink 上报。
    // 非成功时适配器必须保证已加载状态被清理，防止半加载残留。
    virtual LoadResult load(const LoadRequest& request, const UpdateSink& sink, std::stop_token stop) = 0;

    // 同步执行生成（运行在会话工作线程）：调用前会话已确认加载身份匹配。
    virtual SynthesisResult synthesize(const SynthesisRequest& request, const UpdateSink& sink,
                                       std::stop_token stop) = 0;

    // 释放已加载的模型；必须可在任意状态下调用。
    virtual void unload() = 0;
};

// 真实实现由 voc_longcat_tvlib_backend 提供；轻量 CLI 测试链接 fake 提供方。
// 链接期提供方（真实/测试 fake）位于全局模块的 .cpp，按 C++ linkage 导出声明。
extern "C++" { std::unique_ptr<Backend> make_backend(); }

} // namespace voc::inference::longcat::detail
