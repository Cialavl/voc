export module voc.synthesis.longcat;
import std;
import voc.inference.longcat;

export namespace voc::synthesis::longcat {

// 进度/日志回调：按服务 Update 顺序在调用线程同步触发。
using ProgressCallback = std::function<void(const inference::longcat::Update&)>;

// 文件合成用例（供 CLI 等非 GUI 调用方）：内部创建局部 LongCatSession，
// 先加载模型与音色再生成，阻塞到结束并返回服务结果。
inference::longcat::SynthesisResult synthesize_file(const inference::longcat::SynthesisRequest& request,
                                                    const ProgressCallback& on_update = {},
                                                    std::stop_token stop = {});

} // namespace voc::synthesis::longcat
